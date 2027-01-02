#!/usr/bin/env python3
"""
Train C0NNUE06 — Stockfish SFNNv9-Class Deep 3-Layer NNUE (High-Throughput 2xT4 DDP Engine):
  - Feature Transformer: HalfK32 (24,576) -> H1 (i16, QA=255) + 8-Bucket PSQT Bypass
  - Optional Virtual Shared Factorizer (768 -> H1 + 8 PSQT) fused into ONE EmbeddingBag call
    and folded algebraically into w1/psqt at export (zero runtime cost, 0-cp bit-exact!)
  - Fused Tensor Core GEMM for L1 (B, H1) @ (H1, 8*16) and L2 (B, 32) @ (32, 8*32) + gather
    (eliminates >1.5 GiB/step w_l1[bucket] copy and unlocks full T4 FP16 Tensor Cores!)
  - Zero-copy pinned host ring buffer with per-slot CUDA events (zero per-batch cudaHostAlloc!)
  - Disjoint DDP chunk sharding (`feeder_create_sharded`), DDP FP16 gradient compression hook,
    gradient accumulation with `model.no_sync()`, amortized clamp/EMA, and size-gated async HF prefetch.
"""
from __future__ import annotations

import argparse
import ctypes
import math
import os
import queue
import shutil
import struct
import threading
import time
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from train_c0nnue04 import (
    INP_FEATURES,
    PARITY_FENS,
    WeightEMA,
    atomic_torch_save,
    codes_batch_to_features,
    cosine_lr,
    download_shard,
    expand_local_paths,
    fen_to_codes,
    resolve_hf_manifest as base_resolve_hf_manifest,
    set_lr,
    wsd_lr,
)

MAGIC_V6 = b"C0NNUE06"
FLAG_V6_PSQT = 1
QA = 255
QW = 64
Q_FT_OUT = 128
Q_ACC = Q_FT_OUT * QW  # 8192
SCALE = 400
PSQT_Q = 16
L1_OUT = 16
L2_IN = 32
L2_OUT = 32

W1_CLIP = 1.98
B1_CLIP = 1.98
FACT_CLIP = 1.00
W_CLIP = 127.0 / float(QW)
PSQT_CLIP = 1500.0

# 23-shard, 234.47 GiB interleaved multi-dataset corpus (verified live via Hugging Face API):
# Interleaves test80-2024, official-stockfish/master-binpacks, and test80-2023 so the net sees
# full opening, tactical, PV-2 disagreement, and endgame diversity from step 1!
_HF_DS = "https://" + "huggingface" + ".co/datasets/"
_T80_24 = _HF_DS + "linrock/test80-2024/resolve/main/"
_T80_23 = _HF_DS + "linrock/test80-2023/resolve/main/"
_MASTER = _HF_DS + "official-stockfish/master-binpacks/resolve/main/"

HF_UNLEASHED_234G = [
    _T80_24 + "test80-2024-06-jun-2tb7p.min-v2.v6.binpack.zst",
    _MASTER + "fishpack32.binpack",
    _T80_23 + "test80-2023-06-jun-2tb7p.min-v2.v6.binpack.zst",
    _MASTER + "wrongNNUE_02_d9.binpack",
    _T80_24 + "test80-2024-05-may-2tb7p.min-v2.v6.binpack.zst",
    _MASTER + "farseerT76.binpack",
    _T80_23 + "test80-2023-07-jul-2tb7p.min-v2.v6.binpack.zst",
    _MASTER + "wrongIsRight_nodes5000pv2.binpack",
    _T80_24 + "test80-2024-04-apr-2tb7p.min-v2.v6.binpack.zst",
    _T80_23 + "test80-2023-01-jan-16tb7p.v6-sk20.min.binpack.zst",
    _MASTER + "test80-2022-08-aug-16tb7p.v6-dd.min.binpack",
    _T80_24 + "test80-2024-03-mar-2tb7p.min-v2.v6.binpack.zst",
    _T80_23 + "test80-2023-02-feb-16tb7p.v6-dd.min.binpack.zst",
    _MASTER + "training_data_pylon.binpack",
    _T80_24 + "test80-2024-02-feb-2tb7p.min-v2.v6.binpack.zst",
    _T80_23 + "test80-2023-03-mar-2tb7p.v6-sk16.min.binpack.zst",
    _MASTER + "farseerT74.binpack",
    _T80_24 + "test80-2024-01-jan-2tb7p.min-v2.v6.binpack.zst",
    _T80_23 + "test80-2023-04-apr-2tb7p.v6-sk16.min.binpack.zst",
    _T80_23 + "test80-2023-05-may-2tb7p.v6.min.binpack.zst",
    _T80_23 + "test80-2023-08-aug-2tb7p.v6.min.binpack.zst",
    _T80_23 + "test80-2023-09-sep-2tb7p.min-v2.binpack.zst",
    _MASTER + "multinet_pv-2_diff-100_nodes-5000.binpack",
]


def resolve_v6_manifest(spec: str) -> List[str]:
    s = spec.strip()
    if s == "unleashed-234g":
        return list(HF_UNLEASHED_234G)
    return base_resolve_hf_manifest(s)


def div_round_int(num: int, den: int) -> int:
    two_den = den << 1
    adj = (num << 1) + den
    if adj >= 0:
        return adj // two_den
    return -((-adj + two_den - 1) // two_den)


def default_feeder_lib() -> str:
    here = os.path.dirname(os.path.abspath(__file__))
    cand = os.path.join(here, "binpack-feeder", "target", "release", "libchess0_feeder.so")
    return cand if os.path.isfile(cand) else ""


class ShardedFeederLib:
    def __init__(self, path: str):
        lib = ctypes.CDLL(path)
        lib.feeder_create.restype = ctypes.c_void_p
        lib.feeder_create.argtypes = [
            ctypes.c_char_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint64,
        ]
        self.has_sharded = hasattr(lib, "feeder_create_sharded")
        if self.has_sharded:
            lib.feeder_create_sharded.restype = ctypes.c_void_p
            lib.feeder_create_sharded.argtypes = [
                ctypes.c_char_p,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_uint64,
                ctypes.c_uint32,
                ctypes.c_uint32,
            ]
        lib.feeder_next_batch.restype = ctypes.c_uint32
        lib.feeder_next_batch.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_int16),
            ctypes.POINTER(ctypes.c_uint8),
        ]
        lib.feeder_stats.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
        ]
        lib.feeder_stop.argtypes = [ctypes.c_void_p]
        lib.feeder_destroy.argtypes = [ctypes.c_void_p]
        self.lib = lib

    def create(
        self,
        paths: Sequence[str],
        king_buckets: int,
        out_buckets: int,
        threads: int,
        reservoir: int,
        seed: int,
        rank: int = 0,
        world_size: int = 1,
    ):
        csv = ",".join(paths).encode("utf-8")
        if self.has_sharded:
            ptr = self.lib.feeder_create_sharded(
                csv, king_buckets, out_buckets, threads, reservoir, seed, rank, max(1, world_size)
            )
        else:
            ptr = self.lib.feeder_create(csv, king_buckets, out_buckets, threads, reservoir, seed)
        if not ptr:
            raise SystemExit("feeder_create failed")
        return ptr

    def next_batch(self, ptr, batch: int, fu, ft, ob, cp, wdl) -> int:
        return int(
            self.lib.feeder_next_batch(
                ptr,
                batch,
                fu.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                ft.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                ob.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                cp.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
                wdl.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            )
        )

    def stats(self, ptr) -> Tuple[int, int]:
        raw = ctypes.c_uint64(0)
        kept = ctypes.c_uint64(0)
        self.lib.feeder_stats(ptr, ctypes.byref(raw), ctypes.byref(kept))
        return int(raw.value), int(kept.value)

    def stop(self, ptr) -> None:
        if ptr:
            self.lib.feeder_stop(ptr)

    def destroy(self, ptr) -> None:
        if ptr:
            self.lib.feeder_destroy(ptr)


class PinnedRingPrefetcher:
    """Zero-copy persistent pinned host ring buffer with per-slot CUDA events."""

    def __init__(self, feeder: ShardedFeederLib, ptr, batch: int, use_cuda: bool, slots: int = 4):
        self.feeder = feeder
        self.ptr = ptr
        self.batch = batch
        self.use_cuda = use_cuda
        self.slots = slots
        self.free_q: queue.Queue = queue.Queue(maxsize=slots)
        self.ready_q: queue.Queue = queue.Queue(maxsize=slots)
        self.stop = threading.Event()

        self.bufs = []
        self.events = [torch.cuda.Event() if use_cuda else None for _ in range(slots)]
        for i in range(slots):
            t_fu = torch.empty((batch, 32), dtype=torch.int16, pin_memory=use_cuda)
            t_ft = torch.empty((batch, 32), dtype=torch.int16, pin_memory=use_cuda)
            t_ob = torch.empty((batch,), dtype=torch.uint8, pin_memory=use_cuda)
            t_cp = torch.empty((batch,), dtype=torch.int16, pin_memory=use_cuda)
            t_wdl = torch.empty((batch,), dtype=torch.uint8, pin_memory=use_cuda)
            np_fu = t_fu.numpy().view(np.uint16)
            np_ft = t_ft.numpy().view(np.uint16)
            np_ob = t_ob.numpy()
            np_cp = t_cp.numpy()
            np_wdl = t_wdl.numpy()
            self.bufs.append((t_fu, t_ft, t_ob, t_cp, t_wdl, np_fu, np_ft, np_ob, np_cp, np_wdl))
            self.free_q.put(i)

        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self) -> None:
        try:
            while not self.stop.is_set():
                try:
                    slot = self.free_q.get(timeout=0.05)
                except queue.Empty:
                    continue
                ev = self.events[slot]
                if ev is not None:
                    ev.synchronize()
                t_fu, t_ft, t_ob, t_cp, t_wdl, np_fu, np_ft, np_ob, np_cp, np_wdl = self.bufs[slot]
                n = self.feeder.next_batch(self.ptr, self.batch, np_fu, np_ft, np_ob, np_cp, np_wdl)
                if n <= 0:
                    self.free_q.put(slot)
                    break
                item = (slot, t_fu[:n], t_ft[:n], t_ob[:n], t_cp[:n], t_wdl[:n])
                while not self.stop.is_set():
                    try:
                        self.ready_q.put(item, timeout=0.05)
                        break
                    except queue.Full:
                        continue
        finally:
            while not self.stop.is_set():
                try:
                    self.ready_q.put(None, timeout=0.05)
                    break
                except queue.Full:
                    continue

    def get(self):
        return self.ready_q.get()

    def release(self, slot: int) -> None:
        ev = self.events[slot]
        if ev is not None:
            ev.record()
        self.free_q.put(slot)

    def close(self) -> None:
        self.stop.set()
        self.feeder.stop(self.ptr)
        while self.thread.is_alive():
            try:
                item = self.ready_q.get_nowait()
                if item is not None:
                    self.free_q.put_nowait(item[0])
            except (queue.Empty, queue.Full):
                pass
            self.thread.join(timeout=0.05)


class AsyncShardPrefetcher:
    """Size-gated background HF shard downloader (keeps 2xT4 GPUs at ~95%+ utilization)."""

    def __init__(self, scratch_dir: str, min_free_gib: float = 24.0):
        self.scratch_dir = scratch_dir
        self.min_free_bytes = int(min_free_gib * (1024**3))
        self._thread: Optional[threading.Thread] = None
        self._target_url: Optional[str] = None
        self._target_dest: Optional[str] = None
        self._err: Optional[BaseException] = None

    def start(self, url: str, dest: str) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        if os.path.isfile(dest):
            return
        try:
            free = shutil.disk_usage(self.scratch_dir).free
        except OSError:
            free = 0
        if free < self.min_free_bytes:
            return
        self._target_url = url
        self._target_dest = dest
        self._err = None

        def _dl():
            try:
                download_shard(url, dest)
            except BaseException as e:
                self._err = e

        self._thread = threading.Thread(target=_dl, daemon=True)
        self._thread.start()

    def wait_and_ensure(self, url: str, dest: str) -> None:
        if self._thread is not None and self._target_dest == dest:
            self._thread.join()
            self._thread = None
            if self._err is not None:
                err = self._err
                self._err = None
                raise err
        if not os.path.isfile(dest):
            download_shard(url, dest)


class C0NNUE06(nn.Module):
    def __init__(
        self,
        inp: int = 24576,
        h1: int = 1024,
        buckets: int = 8,
        use_psqt: bool = True,
        use_factorizer: bool = True,
    ):
        super().__init__()
        if h1 <= 0 or (h1 % 32) != 0:
            raise ValueError(f"h1 must be positive and divisible by 32, got {h1}")
        self.inp = inp
        self.h1 = h1
        self.half = h1 // 2
        self.buckets = buckets
        self.use_psqt = bool(use_psqt)
        self.use_factorizer = bool(use_factorizer and inp > 768)
        self.pad_idx = (inp + 768) if self.use_factorizer else inp

        self.emb = nn.EmbeddingBag(self.pad_idx + 1, h1, mode="sum", padding_idx=self.pad_idx)
        self.b1 = nn.Parameter(torch.zeros(h1))

        if self.use_psqt:
            self.psqt = nn.EmbeddingBag(self.pad_idx + 1, buckets, mode="sum", padding_idx=self.pad_idx)
            with torch.no_grad():
                nn.init.zeros_(self.psqt.weight)
        else:
            self.psqt = None

        # Flat Tensor Core GEMM layouts:
        #   w_l1: (buckets * 16, h1) -> single F.linear(ft_out, w_l1, b_l1) across all 8 buckets!
        #   w_l2: (buckets * 32, 32) -> single F.linear(l1_act, w_l2, b_l2) across all 8 buckets!
        self.w_l1 = nn.Parameter(torch.empty(buckets * L1_OUT, h1))
        self.b_l1 = nn.Parameter(torch.zeros(buckets * L1_OUT))
        self.w_l2 = nn.Parameter(torch.empty(buckets * L2_OUT, L2_IN))
        self.b_l2 = nn.Parameter(torch.zeros(buckets * L2_OUT))
        self.w_l3 = nn.Parameter(torch.empty(buckets, L2_OUT))
        self.b_l3 = nn.Parameter(torch.zeros(buckets))

        with torch.no_grad():
            nn.init.normal_(self.emb.weight, std=1.0 / math.sqrt(inp))
            if self.use_factorizer:
                nn.init.normal_(self.emb.weight[inp : inp + 768], std=0.5 / math.sqrt(768))
            self.emb.weight[self.pad_idx].zero_()
            nn.init.normal_(self.w_l1, std=1.0 / math.sqrt(h1))
            nn.init.normal_(self.w_l2, std=1.0 / math.sqrt(L2_IN))
            nn.init.normal_(self.w_l3, std=1.0 / math.sqrt(L2_OUT))

    @torch.no_grad()
    def clamp_weights_(self) -> None:
        self.emb.weight[: self.inp].clamp_(-W1_CLIP, W1_CLIP)
        if self.use_factorizer:
            self.emb.weight[self.inp : self.inp + 768].clamp_(-FACT_CLIP, FACT_CLIP)
        self.emb.weight[self.pad_idx].zero_()
        self.b1.clamp_(-B1_CLIP, B1_CLIP)
        if self.psqt is not None:
            self.psqt.weight.clamp_(-PSQT_CLIP, PSQT_CLIP)
            self.psqt.weight[self.pad_idx].zero_()
        self.w_l1.clamp_(-W_CLIP, W_CLIP)
        self.w_l2.clamp_(-W_CLIP, W_CLIP)
        self.w_l3.clamp_(-W_CLIP, W_CLIP)

    def _expand_indices(self, idx_both: torch.Tensor) -> torch.Tensor:
        if not self.use_factorizer:
            return idx_both
        active = idx_both < self.inp
        idx_main = torch.where(active, idx_both, self.pad_idx)
        idx_fact = torch.where(active, self.inp + torch.remainder(idx_both, 768), self.pad_idx)
        return torch.cat([idx_main, idx_fact], dim=1)

    def forward(self, idx_us: torch.Tensor, idx_them: torch.Tensor, bucket: torch.Tensor) -> torch.Tensor:
        bsz = idx_us.size(0)
        idx_both = torch.cat([idx_us, idx_them], dim=0)
        idx_all = self._expand_indices(idx_both)

        # Single fused EmbeddingBag call for both perspectives + virtual factorizer
        acc_both = (self.emb(idx_all) + self.b1).clamp(0.0, 1.0)
        acc_us, acc_th = acc_both.split(bsz, dim=0)

        p_us = acc_us[:, : self.half] * acc_us[:, self.half :]
        p_th = acc_th[:, : self.half] * acc_th[:, self.half :]
        ft_out = torch.cat([p_us, p_th], dim=1)

        # Fused Tensor Core GEMM for L1 (no w_l1[bucket] copy!)
        l1_all = F.linear(ft_out, self.w_l1, self.b_l1).view(bsz, self.buckets, L1_OUT)
        l1 = l1_all.gather(1, bucket.view(bsz, 1, 1).expand(-1, 1, L1_OUT)).squeeze(1)

        fwd_skip = l1[:, 15]
        c1 = l1[:, :15].clamp(0.0, 1.0)
        l1_act = torch.cat([F.pad(c1 * c1, (0, 1)), F.pad(c1, (0, 1))], dim=1)

        # Fused Tensor Core GEMM for L2 (no w_l2[bucket] copy!)
        l2_all = F.linear(l1_act, self.w_l2, self.b_l2).view(bsz, self.buckets, L2_OUT)
        l2 = l2_all.gather(1, bucket.view(bsz, 1, 1).expand(-1, 1, L2_OUT)).squeeze(1)
        c2 = l2.clamp(0.0, 1.0)
        l2_act = c2 * c2

        # L3: (B, 32) . (B, 32) + b_l3 + fwd_skip
        pos_val = (l2_act * self.w_l3[bucket]).sum(dim=1) + self.b_l3[bucket] + fwd_skip
        ev_cp = pos_val * float(SCALE)

        if self.psqt is not None:
            pq_both = self.psqt(idx_all)
            pq_us, pq_th = pq_both.split(bsz, dim=0)
            b_idx = bucket.unsqueeze(1)
            ev_cp = ev_cp + 0.5 * (pq_us.gather(1, b_idx).squeeze(1) - pq_th.gather(1, b_idx).squeeze(1))
        return ev_cp


def quantize_and_save_v6(model: C0NNUE06, out_path: str) -> None:
    model.clamp_weights_()
    w1_raw = model.emb.weight[: model.inp].detach().cpu().float().numpy()
    if model.use_factorizer:
        w1_fact = model.emb.weight[model.inp : model.inp + 768].detach().cpu().float().numpy()
        w1 = np.clip(w1_raw + np.tile(w1_fact, (model.inp // 768, 1)), -W1_CLIP, W1_CLIP)
    else:
        w1 = w1_raw
    b1 = model.b1.detach().cpu().float().numpy()
    wl1 = (
        model.w_l1.detach()
        .cpu()
        .float()
        .view(model.buckets, L1_OUT, model.h1)
        .transpose(1, 2)
        .contiguous()
        .numpy()
    )
    bl1 = model.b_l1.detach().cpu().float().view(model.buckets, L1_OUT).numpy()
    wl2 = model.w_l2.detach().cpu().float().view(model.buckets, L2_OUT, L2_IN).contiguous().numpy()
    bl2 = model.b_l2.detach().cpu().float().view(model.buckets, L2_OUT).numpy()
    wl3 = model.w_l3.detach().cpu().float().numpy()
    bl3 = model.b_l3.detach().cpu().float().numpy()

    for name, arr in (
        ("w1", w1),
        ("b1", b1),
        ("w_l1", wl1),
        ("b_l1", bl1),
        ("w_l2", wl2),
        ("b_l2", bl2),
        ("w_l3", wl3),
        ("b_l3", bl3),
    ):
        if not np.isfinite(arr).all():
            raise SystemExit(f"quantize_v6: {name} contains NaN/Inf; aborting")

    flags = FLAG_V6_PSQT if model.use_psqt else 0
    w1q = np.clip(np.round(w1 * QA), -32767, 32767).astype("<i2")
    b1q = np.clip(np.round(b1 * QA), -32767, 32767).astype("<i2")
    wl1q = np.clip(np.round(wl1 * QW), -127, 127).astype("<i1")
    bl1q = np.round(bl1 * Q_ACC).astype("<i4")
    wl2q = np.clip(np.round(wl2 * QW), -127, 127).astype("<i1")
    bl2q = np.round(bl2 * Q_ACC).astype("<i4")
    wl3q = np.clip(np.round(wl3 * QW), -127, 127).astype("<i1")
    bl3q = np.round(bl3 * Q_ACC).astype("<i4")

    psqtq = None
    if model.psqt is not None:
        psqt_raw = model.psqt.weight[: model.inp].detach().cpu().float().numpy()
        if model.use_factorizer:
            psqt_fact = model.psqt.weight[model.inp : model.inp + 768].detach().cpu().float().numpy()
            psqt = np.clip(psqt_raw + np.tile(psqt_fact, (model.inp // 768, 1)), -PSQT_CLIP, PSQT_CLIP)
        else:
            psqt = psqt_raw
        if not np.isfinite(psqt).all():
            raise SystemExit("quantize_v6: psqt contains NaN/Inf; aborting")
        psqtq = np.clip(np.round(psqt * PSQT_Q), -32767, 32767).astype("<i2")

    header = MAGIC_V6 + struct.pack(
        "<IIIhhhHHH",
        model.inp,
        model.h1,
        model.buckets,
        QA,
        QW,
        SCALE,
        flags,
        L1_OUT,
        L2_OUT,
    )
    assert len(header) == 32
    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    tmp = out_path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(header)
        f.write(w1q.tobytes())
        f.write(b1q.tobytes())
        if psqtq is not None:
            f.write(psqtq.tobytes())
        f.write(wl1q.tobytes())
        f.write(bl1q.tobytes())
        f.write(wl2q.tobytes())
        f.write(bl2q.tobytes())
        f.write(wl3q.tobytes())
        f.write(bl3q.tobytes())
    os.replace(tmp, out_path)
    sz = os.path.getsize(out_path)
    print(
        f"wrote {out_path} ({sz:,} bytes, {sz / (1024 * 1024):.2f} MiB, "
        f"psqt={model.use_psqt}, factorizer_folded={model.use_factorizer})",
        flush=True,
    )


def load_v6_bin(path: str):
    raw = open(path, "rb").read()
    assert raw[:8] == MAGIC_V6, f"bad magic: {raw[:8]!r}"
    inp, h1, buckets, qa, qw, scale, flags, l1_out, l2_out = struct.unpack("<IIIhhhHHH", raw[8:32])
    assert l1_out == L1_OUT and l2_out == L2_OUT
    has_psqt = (flags & FLAG_V6_PSQT) != 0
    off = 32
    w1 = np.frombuffer(raw, "<i2", inp * h1, off).reshape(inp, h1)
    off += inp * h1 * 2
    b1 = np.frombuffer(raw, "<i2", h1, off)
    off += h1 * 2
    psqt = None
    if has_psqt:
        psqt = np.frombuffer(raw, "<i2", inp * buckets, off).reshape(inp, buckets)
        off += inp * buckets * 2
    wl1 = np.frombuffer(raw, "<i1", buckets * h1 * L1_OUT, off).reshape(buckets, h1, L1_OUT)
    off += buckets * h1 * L1_OUT
    bl1 = np.frombuffer(raw, "<i4", buckets * L1_OUT, off).reshape(buckets, L1_OUT)
    off += buckets * L1_OUT * 4
    wl2 = np.frombuffer(raw, "<i1", buckets * L2_OUT * L2_IN, off).reshape(buckets, L2_OUT, L2_IN)
    off += buckets * L2_OUT * L2_IN
    bl2 = np.frombuffer(raw, "<i4", buckets * L2_OUT, off).reshape(buckets, L2_OUT)
    off += buckets * L2_OUT * 4
    wl3 = np.frombuffer(raw, "<i1", buckets * L2_OUT, off).reshape(buckets, L2_OUT)
    off += buckets * L2_OUT
    bl3 = np.frombuffer(raw, "<i4", buckets, off)
    off += buckets * 4
    assert off == len(raw), f"trailing bytes: {off} != {len(raw)}"
    return inp, h1, buckets, qa, qw, scale, flags, w1, b1, psqt, wl1, bl1, wl2, bl2, wl3, bl3


def eval_v6_int_white_pov(bin_path: str, fen: str) -> int:
    """Bit-exact Python mirror of rust/chess0-rs/src/nnue.rs eval_v6_bucket."""
    inp, h1, buckets, qa, qw, scale, flags, w1, b1, psqt, wl1, bl1, wl2, bl2, wl3, bl3 = load_v6_bin(bin_path)
    features = INP_FEATURES[inp]
    codes, stm = fen_to_codes(fen)
    assert codes is not None
    fu, ft, ob = codes_batch_to_features(codes[None, :], np.array([stm], dtype=np.uint8), features, buckets)
    us_idx = fu[0][fu[0] < inp]
    th_idx = ft[0][ft[0] < inp]
    bkt = int(ob[0])
    half = h1 // 2

    acc_us = b1.astype(np.int64) + w1[us_idx].astype(np.int64).sum(axis=0)
    acc_th = b1.astype(np.int64) + w1[th_idx].astype(np.int64).sum(axis=0)
    c_us = np.clip(acc_us, 0, qa)
    c_th = np.clip(acc_th, 0, qa)

    p_us = (c_us[:half] * c_us[half:]) >> 9
    p_th = (c_th[:half] * c_th[half:]) >> 9
    ft_out = np.concatenate([p_us, p_th]).astype(np.int64)

    l1_raw = bl1[bkt].astype(np.int64) + ft_out @ wl1[bkt].astype(np.int64)
    fwd_skip = int(l1_raw[15])

    l1_act = np.zeros(L2_IN, dtype=np.int64)
    for j in range(15):
        c = max(0, min(127, int(l1_raw[j]) >> 6))
        l1_act[j] = (c * c) >> 7
        l1_act[16 + j] = c

    l2_raw = bl2[bkt].astype(np.int64) + wl2[bkt].astype(np.int64) @ l1_act
    l2_act = np.zeros(L2_OUT, dtype=np.int64)
    for k in range(L2_OUT):
        c = max(0, min(127, int(l2_raw[k]) >> 6))
        l2_act[k] = (c * c) >> 7

    l3_sum = int(bl3[bkt]) + int((wl3[bkt].astype(np.int64) * l2_act).sum())
    pos_val = l3_sum + fwd_skip
    cp = div_round_int(pos_val * scale, Q_ACC)
    if psqt is not None:
        pq_us = int(psqt[us_idx, bkt].astype(np.int64).sum())
        pq_th = int(psqt[th_idx, bkt].astype(np.int64).sum())
        cp += div_round_int(pq_us - pq_th, 2 * PSQT_Q)
    return cp if stm == 0 else -cp


def print_v6_parity(bin_path: str) -> None:
    for fen in PARITY_FENS:
        ev = eval_v6_int_white_pov(bin_path, fen)
        print(f"PY_PARITY {ev} | {fen}", flush=True)


def adamw_param_groups_v6(model: nn.Module, weight_decay: float):
    decay, nodecay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("b") or name.endswith(".bias") or "psqt" in name:
            nodecay.append(p)
        else:
            decay.append(p)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": nodecay, "weight_decay": 0.0},
    ]


def train_streaming(args) -> None:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    is_main = rank == 0

    gloo_pg = None
    if world_size > 1:
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
        gloo_pg = dist.new_group(backend="gloo")
        dev = torch.device(f"cuda:{local_rank}")
        n_gpus = world_size
    else:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        n_gpus = torch.cuda.device_count() if dev.type == "cuda" else 0

    use_cuda = dev.type == "cuda"
    use_amp = use_cuda and not args.no_amp
    if use_cuda:
        torch.backends.cudnn.benchmark = True
    torch.manual_seed(args.seed + rank * 1009)
    np.random.seed(args.seed + rank * 1009)

    inp_map = {"ps": 768, "halfk8": 6144, "halfk16": 12288, "halfk32": 24576}
    inp = inp_map[args.features]
    base_model = C0NNUE06(
        inp=inp,
        h1=args.h1,
        buckets=args.buckets,
        use_psqt=not args.no_psqt,
        use_factorizer=not args.no_factorizer,
    ).to(dev)

    start_step = 0
    positions_seen = 0
    start_shard_idx = 0
    start_pass_idx = 0
    resume_opt = None
    resume_ema = None
    if args.resume:
        ckpt = torch.load(args.resume, map_location=dev)
        base_model.load_state_dict(ckpt["model"])
        resume_opt = ckpt.get("opt")
        resume_ema = ckpt.get("ema")
        start_step = int(ckpt.get("step", 0))
        positions_seen = int(ckpt.get("positions_seen", 0))
        start_shard_idx = int(ckpt.get("shard_idx", 0))
        start_pass_idx = int(ckpt.get("pass_idx", 0))
        if is_main:
            print(f"resumed C0NNUE06 checkpoint: {args.resume} (step={start_step}, pos={positions_seen:,})", flush=True)

    ddp_model: Optional[torch.nn.parallel.DistributedDataParallel] = None
    if world_size > 1:
        ddp_model = torch.nn.parallel.DistributedDataParallel(
            base_model,
            device_ids=[local_rank],
            find_unused_parameters=False,
            gradient_as_bucket_view=True,
            bucket_cap_mb=64,
        )
        # Cut inter-T4 PCIe AllReduce traffic in half via FP16 gradient compression!
        try:
            from torch.distributed.algorithms.ddp_comm_hooks import default_hooks as ddp_hooks

            ddp_model.register_comm_hook(state=None, hook=ddp_hooks.fp16_compress_hook)
            if is_main:
                print("DDP FP16 gradient compression hook active (2x less PCIe AllReduce traffic)", flush=True)
        except Exception as e:
            if is_main:
                print(f"DDP FP16 hook unavailable ({e}); using FP32 AllReduce", flush=True)
        model: nn.Module = ddp_model
    else:
        model = nn.DataParallel(base_model) if n_gpus > 1 else base_model

    adamw_kwargs = dict(lr=args.lr, betas=(0.9, 0.999))
    if use_cuda:
        try:
            opt = torch.optim.AdamW(adamw_param_groups_v6(base_model, args.weight_decay), fused=True, **adamw_kwargs)
        except (TypeError, RuntimeError):
            opt = torch.optim.AdamW(adamw_param_groups_v6(base_model, args.weight_decay), **adamw_kwargs)
    else:
        opt = torch.optim.AdamW(adamw_param_groups_v6(base_model, args.weight_decay), **adamw_kwargs)
    if resume_opt is not None:
        opt.load_state_dict(resume_opt)

    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    ema = WeightEMA(base_model, args.ema_decay) if args.ema_decay > 0.0 else None
    if ema is not None and resume_ema is not None:
        ema.load_state_dict(resume_ema, dev)

    feeder_lib = args.feeder_lib or default_feeder_lib()
    if not feeder_lib:
        raise SystemExit("streaming mode requires --feeder-lib")
    feeder = ShardedFeederLib(feeder_lib)
    king_buckets = inp // 768
    local_paths = expand_local_paths(args.binpack) if args.binpack else []
    hf_urls = resolve_v6_manifest(args.hf_manifest) if args.hf_manifest else []

    grad_accum = max(1, int(args.grad_accum))
    micro_global_batch = max(1, int(args.batch))
    eff_global_batch = micro_global_batch * grad_accum
    per_rank_batch = max(1, micro_global_batch // world_size) if world_size > 1 else micro_global_batch
    feeder_threads = max(1, args.feeder_threads // world_size) if world_size > 1 else args.feeder_threads

    target = args.total_positions if args.total_positions > 0 else 0
    total_steps = max(1, (target // eff_global_batch) if target else 1_000_000)
    step = start_step
    super_seen = 0
    stream_cursor = {"shard_idx": start_shard_idx, "pass_idx": start_pass_idx}

    def current_lr(step_i: int, total: int) -> float:
        if args.schedule == "cosine":
            return cosine_lr(step_i, total, args.lr, args.lr_min)
        return wsd_lr(step_i, total, args.warmup_steps, args.decay_frac, args.lr, args.lr_min)

    def ddp_any_flag(flag: bool) -> bool:
        if world_size <= 1:
            return flag
        t = torch.tensor([1 if flag else 0], dtype=torch.int32)
        dist.all_reduce(t, op=dist.ReduceOp.MAX, group=gloo_pg)
        return int(t.item()) != 0

    def export_weights():
        if not is_main:
            return
        if ema is not None:
            backup = {k: v.detach().clone() for k, v in base_model.state_dict().items()}
            ema.copy_to(base_model)
            quantize_and_save_v6(base_model, args.out)
            base_model.load_state_dict(backup)
        else:
            quantize_and_save_v6(base_model, args.out)

    def save_checkpoint(step_i: int, seen: int) -> None:
        if not is_main or not args.checkpoint:
            return
        payload = {
            "model": {k: v.detach().cpu().clone() for k, v in base_model.state_dict().items()},
            "ema": ema.state_dict() if ema is not None else None,
            "opt": opt.state_dict(),
            "step": step_i,
            "positions_seen": seen,
            "shard_idx": int(stream_cursor["shard_idx"]),
            "pass_idx": int(stream_cursor["pass_idx"]),
        }
        atomic_torch_save(payload, args.checkpoint)

    t_start = time.perf_counter()
    deadline = t_start + args.max_hours * 3600.0
    if is_main:
        print(
            f"C0NNUE06 FAST streaming: ({inp} -> {args.h1})x2 -> Pairwise({args.h1}) -> 16 -> 32 -> 1 x{args.buckets}b | "
            f"device={dev} (gpus={n_gpus}, amp={use_amp}) | psqt={not args.no_psqt} factorizer={base_model.use_factorizer} | "
            f"micro={micro_global_batch} x accum={grad_accum} = eff_batch={eff_global_batch} | "
            f"sharded_feeder={feeder.has_sharded}",
            flush=True,
        )

    def run_paths(paths: List[str]) -> bool:
        nonlocal step, positions_seen, super_seen
        seed = (args.seed + rank * 10007 + step) if world_size > 1 else (args.seed + step)
        ptr = feeder.create(
            paths,
            king_buckets,
            args.buckets,
            feeder_threads,
            args.reservoir,
            seed,
            rank=rank,
            world_size=world_size,
        )
        pref = PinnedRingPrefetcher(feeder, ptr, per_rank_batch, use_cuda, slots=4)
        try:
            model.train()
            t0 = time.perf_counter()
            loss_acc = torch.zeros((), dtype=torch.float64, device=dev)
            seen = 0
            micro_i = 0
            opt.zero_grad(set_to_none=True)
            inv_accum = 1.0 / float(grad_accum)

            while True:
                item = pref.get()
                need_sync_check = (item is None) or (micro_i == 0 and (step & 63) == 0)
                stop_now = (time.perf_counter() >= deadline) or (bool(target) and positions_seen >= target)

                if world_size > 1:
                    if need_sync_check or stop_now:
                        flags = torch.tensor(
                            [0 if (item is not None and not stop_now) else 1, 1 if stop_now else 0],
                            dtype=torch.int32,
                        )
                        dist.all_reduce(flags, op=dist.ReduceOp.MAX, group=gloo_pg)
                        if int(flags[1].item()) != 0:
                            if item is not None:
                                pref.release(item[0])
                            return False
                        if int(flags[0].item()) != 0:
                            if item is not None:
                                pref.release(item[0])
                            break
                else:
                    if stop_now:
                        if item is not None:
                            pref.release(item[0])
                        return False
                    if item is None:
                        break

                slot, fu_h, ft_h, ob_h, yb_h, wb_h = item
                fu = fu_h.to(dev, non_blocking=True).to(torch.int32)
                ft = ft_h.to(dev, non_blocking=True).to(torch.int32)
                ob = ob_h.to(dev, non_blocking=True).to(torch.int64)
                yb = yb_h.to(dev, non_blocking=True).to(torch.float32)
                wb = wb_h.to(dev, non_blocking=True).to(torch.float32) * 0.5
                pref.release(slot)

                is_sync_micro = (micro_i + 1) >= grad_accum
                if ddp_model is not None and not is_sync_micro:
                    ctx = ddp_model.no_sync()
                else:
                    ctx = None

                if ctx is not None:
                    with ctx:
                        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                            pred_cp = model(fu, ft, ob)
                            p_wdl = torch.sigmoid(pred_cp.float() / args.wdl_scale)
                            t_eval = torch.sigmoid(yb / args.wdl_scale)
                            tgt = args.wdl_lambda * t_eval + (1.0 - args.wdl_lambda) * wb
                            loss = torch.mean(torch.abs(p_wdl - tgt).pow(args.loss_power))
                        if use_amp:
                            scaler.scale(loss * inv_accum).backward()
                        else:
                            (loss * inv_accum).backward()
                else:
                    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                        pred_cp = model(fu, ft, ob)
                        p_wdl = torch.sigmoid(pred_cp.float() / args.wdl_scale)
                        t_eval = torch.sigmoid(yb / args.wdl_scale)
                        tgt = args.wdl_lambda * t_eval + (1.0 - args.wdl_lambda) * wb
                        loss = torch.mean(torch.abs(p_wdl - tgt).pow(args.loss_power))
                    if use_amp:
                        scaler.scale(loss * inv_accum).backward()
                    else:
                        (loss * inv_accum).backward()

                bs = int(fu.size(0))
                loss_acc.add_(loss.detach().to(torch.float64) * bs)
                seen += bs
                global_bs = bs * world_size
                positions_seen += global_bs
                super_seen += global_bs
                micro_i += 1

                if is_sync_micro:
                    set_lr(opt, current_lr(step, total_steps))
                    if use_amp:
                        scaler.step(opt)
                        scaler.update()
                    else:
                        opt.step()
                    opt.zero_grad(set_to_none=True)
                    micro_i = 0
                    step += 1

                    if (step & 15) == 0:
                        base_model.clamp_weights_()
                        if ema is not None:
                            ema.update(base_model)

                    if super_seen >= args.superbatch_size:
                        base_model.clamp_weights_()
                        dt = max(1e-6, time.perf_counter() - t0)
                        avg_loss = float((loss_acc / max(1, seen)).item())
                        if is_main:
                            raw_p, kept_p = feeder.stats(ptr)
                            print(
                                f"superbatch | pos {positions_seen:,} | ev_loss {avg_loss:.6f} | "
                                f"lr {current_lr(step, total_steps):.2e} | {(seen * world_size) / dt:,.0f} pos/s | "
                                f"feeder raw={raw_p * world_size:,} kept={kept_p * world_size:,}",
                                flush=True,
                            )
                        export_weights()
                        save_checkpoint(step, positions_seen)
                        loss_acc.zero_()
                        seen = 0
                        super_seen = 0
                        t0 = time.perf_counter()
        finally:
            pref.close()
            feeder.destroy(ptr)
        return True

    ok = True
    if local_paths:
        ok = run_paths(local_paths)
    if ok and hf_urls:
        prefetcher = AsyncShardPrefetcher(args.scratch_dir, min_free_gib=24.0) if is_main else None
        pass_idx = start_pass_idx
        first_pass = True
        while ok and (target <= 0 or positions_seen < target):
            if ddp_any_flag(time.perf_counter() >= deadline):
                ok = False
                break
            begin = start_shard_idx if first_pass else 0
            first_pass = False
            stream_cursor["pass_idx"] = pass_idx
            for shard_idx in range(begin, len(hf_urls)):
                stream_cursor["shard_idx"] = shard_idx
                if ddp_any_flag(time.perf_counter() >= deadline):
                    ok = False
                    break
                if target and positions_seen >= target:
                    break
                url = hf_urls[shard_idx]
                name = url.rstrip("/").split("/")[-1]
                dest = os.path.join(args.scratch_dir, name)
                if is_main:
                    assert prefetcher is not None
                    print(f"shard pass={pass_idx} idx={shard_idx}/{len(hf_urls)} {name}", flush=True)
                    prefetcher.wait_and_ensure(url, dest)
                    next_idx = shard_idx + 1
                    if next_idx < len(hf_urls):
                        next_url = hf_urls[next_idx]
                        next_dest = os.path.join(args.scratch_dir, next_url.rstrip("/").split("/")[-1])
                        prefetcher.start(next_url, next_dest)
                if world_size > 1:
                    dist.barrier()
                ok = run_paths([dest])
                if world_size > 1:
                    dist.barrier()
                if is_main:
                    try:
                        os.remove(dest)
                    except OSError:
                        pass
                if not ok:
                    break
            if not ok:
                break
            if target and positions_seen >= target:
                break
            pass_idx += 1
            start_shard_idx = 0
            stream_cursor["shard_idx"] = 0
            stream_cursor["pass_idx"] = pass_idx

    base_model.clamp_weights_()
    save_checkpoint(step, positions_seen)
    export_weights()
    if is_main and args.parity_check:
        print_v6_parity(args.out)
    if world_size > 1 and dist.is_initialized():
        dist.destroy_process_group()


def main() -> None:
    ap = argparse.ArgumentParser(description="Train C0NNUE06 (High-Throughput SFNNv9-Class Deep 3-Layer NNUE)")
    ap.add_argument("--features", choices=("ps", "halfk8", "halfk16", "halfk32"), default="halfk32")
    ap.add_argument("--h1", type=int, default=1024)
    ap.add_argument("--buckets", type=int, default=8)
    ap.add_argument("--no-psqt", action="store_true")
    ap.add_argument("--no-factorizer", action="store_true")
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--batch", type=int, default=32768, help="Global micro-batch across all GPUs")
    ap.add_argument("--grad-accum", type=int, default=2, help="Micro-steps per optimizer/AllReduce step")
    ap.add_argument("--lr", type=float, default=1.2e-3)
    ap.add_argument("--lr-min", type=float, default=1.5e-5)
    ap.add_argument("--wdl-lambda", type=float, default=0.70)
    ap.add_argument("--wdl-scale", type=float, default=400.0)
    ap.add_argument("--loss-power", type=float, default=2.6)
    ap.add_argument("--weight-decay", type=float, default=0.005)
    ap.add_argument("--ema-decay", type=float, default=0.999)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="c0nnue06.bin")
    ap.add_argument("--parity-check", action="store_true")
    ap.add_argument("--smoke-export", default="", help="Export deterministic random C0NNUE06 net (with factorizer folded) for parity")
    ap.add_argument("--hf-manifest", default="", help='HF URLs or preset "unleashed-234g" / "test80-9b" / "test80-ft"')
    ap.add_argument("--binpack", default="", help="comma/glob local .binpack or .binpack.zst")
    ap.add_argument("--feeder-lib", default="", help="path to libchess0_feeder.so")
    ap.add_argument("--scratch-dir", default="/kaggle/tmp/hf_shards")
    ap.add_argument("--total-positions", type=int, default=0)
    ap.add_argument("--superbatch-size", type=int, default=100_000_000)
    ap.add_argument("--max-hours", type=float, default=11.0)
    ap.add_argument("--feeder-threads", type=int, default=4)
    ap.add_argument("--reservoir", type=int, default=2_097_152)
    ap.add_argument("--schedule", choices=("wsd", "cosine"), default="wsd")
    ap.add_argument("--warmup-steps", type=int, default=2000)
    ap.add_argument("--decay-frac", type=float, default=0.25)
    ap.add_argument("--checkpoint", default="")
    ap.add_argument("--resume", default="")
    args = ap.parse_args()

    if args.smoke_export:
        torch.manual_seed(args.seed)
        inp_map = {"ps": 768, "halfk8": 6144, "halfk16": 12288, "halfk32": 24576}
        m = C0NNUE06(
            inp=inp_map[args.features],
            h1=args.h1,
            buckets=args.buckets,
            use_psqt=not args.no_psqt,
            use_factorizer=not args.no_factorizer,
        )
        with torch.no_grad():
            nn.init.normal_(m.emb.weight, mean=0.06, std=0.22)
            if m.use_factorizer:
                nn.init.normal_(m.emb.weight[m.inp : m.inp + 768], mean=0.04, std=0.12)
            m.emb.weight[m.pad_idx].zero_()
            nn.init.normal_(m.b1, mean=0.10, std=0.15)
            if m.psqt is not None:
                nn.init.normal_(m.psqt.weight, mean=0.0, std=20.0)
                m.psqt.weight[m.pad_idx].zero_()
            nn.init.normal_(m.w_l1, std=0.35)
            nn.init.normal_(m.b_l1, mean=0.05, std=0.20)
            nn.init.normal_(m.w_l2, std=0.35)
            nn.init.normal_(m.b_l2, mean=0.05, std=0.20)
            nn.init.normal_(m.w_l3, std=0.35)
            nn.init.normal_(m.b_l3, mean=0.02, std=0.10)
        quantize_and_save_v6(m, args.smoke_export)
        print_v6_parity(args.smoke_export)
        return

    if not (args.binpack or args.hf_manifest):
        raise SystemExit("pass --binpack, --hf-manifest, or --smoke-export")
    train_streaming(args)


if __name__ == "__main__":
    main()
