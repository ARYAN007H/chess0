#!/usr/bin/env python3
"""
Train C0NNUE06 — Stockfish SFNNv9-Class Deep 3-Layer NNUE (Bare-Metal CUDA + 2xT4 DDP Engine):
  - Feature Transformer: HalfK32 (24,576) -> H1 (i16, QA=255) + 8-Bucket PSQT Bypass
  - Exact Algebraic Virtual Factorizer (w1_eff = w1_main + w1_fact.tile(K, 1)):
      * Forward reads ONLY w1_eff (half the lookups, zero % 768, zero 64-col expansion)
      * Backward computes grad_w1_fact = grad_w1_eff.view(K, 768, H1).sum(0) (ZERO 10,000-way factorizer atomics!)
  - Custom Fused CUDA Kernel (`c0nnue06_ft_cuda.cu`):
      * Single-pass FP16 gather (breaks on padding!) + b1 + clamp(0,1) + Pairwise CReLU + PSQT
      * 8-pos tiled backward with ~75% zero-gradient atomicAdd skip & GradScaler-safe FP32 atomics
      * Built-in forward+backward mathematical self-test + automatic PyTorch fallback
  - Fused Tensor Core GEMM for L1/L2, zero-copy pinned ring buffer, sharded seek-skip Rust feeder,
    deadlock-free lockstep DDP, FP16 gradient compression, resumable atomic HF shard prefetch, NaN-proof saves.
"""
from __future__ import annotations

import argparse
import ctypes
import math
import os
import queue
import shutil
import struct
import subprocess
import threading
import time
from typing import Dict, List, Optional, Sequence, Tuple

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

_CUDA_EXT = None
_CUDA_EXT_TRIED = False


def load_c0nnue06_cuda_ext(build_dir: str = "/tmp/c0nnue06_cuda_ext", verbose: bool = False):
    global _CUDA_EXT, _CUDA_EXT_TRIED
    if _CUDA_EXT_TRIED:
        return _CUDA_EXT
    _CUDA_EXT_TRIED = True
    if not torch.cuda.is_available():
        return None
    cu_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "c0nnue06_ft_cuda.cu")
    if not os.path.isfile(cu_path):
        return None
    try:
        from torch.utils.cpp_extension import load as load_cpp_ext

        os.makedirs(build_dir, exist_ok=True)
        _CUDA_EXT = load_cpp_ext(
            name="c0nnue06_ft_cuda_ext",
            sources=[cu_path],
            build_directory=build_dir,
            extra_cuda_cflags=["-O3", "--use_fast_math"],
            verbose=verbose,
        )
        return _CUDA_EXT
    except Exception as e:
        print(f"[warn] c0nnue06_ft_cuda compile failed ({e}); falling back to PyTorch eager FT", flush=True)
        _CUDA_EXT = None
        return None


class _FusedFtPairwisePsqtFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, idx_us, idx_them, bucket_u8, w1_main, w1_fact, b1, psqt_main, psqt_fact, ext, cache_box):
        inp = int(w1_main.size(0))
        h1 = int(w1_main.size(1))
        has_fact = w1_fact is not None
        has_psqt = psqt_main is not None
        has_psqt_fact = has_psqt and (psqt_fact is not None)

        cache_key = (
            w1_main._version,
            w1_fact._version if has_fact else -1,
            b1._version,
            psqt_main._version if has_psqt else -1,
            psqt_fact._version if has_psqt_fact else -1,
            str(w1_main.device),
        )
        if cache_box is not None and cache_box[0] == cache_key and cache_box[1] is not None:
            w1_h, b1_h, pq_f = cache_box[1]
        else:
            w1_m = w1_main.float().contiguous()
            w1_f = w1_fact.float().contiguous() if has_fact else torch.empty(0, device=w1_m.device, dtype=torch.float32)
            w1_h = ext.fuse_w1_fp16(w1_m, w1_f)
            b1_h = b1.to(torch.float16).contiguous()
            if has_psqt:
                if has_psqt_fact:
                    kb = inp // 768
                    pq_f = (psqt_main.view(kb, 768, -1) + psqt_fact.unsqueeze(0)).reshape(inp, -1).float().contiguous()
                else:
                    pq_f = psqt_main.float().contiguous()
            else:
                pq_f = torch.empty(0, device=w1_m.device, dtype=torch.float32)
            if cache_box is not None:
                cache_box[0] = cache_key
                cache_box[1] = (w1_h, b1_h, pq_f)

        ft_out, saved_acc, psqt_persp = ext.fwd(idx_us, idx_them, bucket_u8, w1_h, b1_h, pq_f)
        ctx.save_for_backward(saved_acc, idx_us, idx_them, bucket_u8)
        ctx.inp = inp
        ctx.h1 = h1
        ctx.buckets = int(psqt_main.size(1)) if has_psqt else 0
        ctx.has_fact = has_fact
        ctx.has_psqt = has_psqt
        ctx.has_psqt_fact = has_psqt_fact
        ctx.ext = ext
        return ft_out, psqt_persp

    @staticmethod
    def backward(ctx, grad_ft_out, grad_psqt_persp):
        saved_acc, idx_us, idx_them, bucket_u8 = ctx.saved_tensors
        gp = (
            grad_psqt_persp
            if (ctx.has_psqt and grad_psqt_persp is not None)
            else torch.empty(0, device=saved_acc.device, dtype=torch.float32)
        )
        grad_w1, grad_b1, grad_psqt = ctx.ext.bwd(
            grad_ft_out, saved_acc, idx_us, idx_them, bucket_u8, gp, ctx.inp, ctx.h1, ctx.buckets
        )
        kb = ctx.inp // 768
        if ctx.has_fact:
            if hasattr(ctx.ext, "reduce_fact_grad"):
                grad_w1_fact = ctx.ext.reduce_fact_grad(grad_w1)
            else:
                grad_w1_fact = grad_w1.view(kb, 768, ctx.h1).sum(dim=0)
        else:
            grad_w1_fact = None
        grad_psqt_main = grad_psqt if ctx.has_psqt else None
        grad_psqt_fact = grad_psqt.view(kb, 768, ctx.buckets).sum(dim=0) if ctx.has_psqt_fact else None
        return None, None, None, grad_w1, grad_w1_fact, grad_b1, grad_psqt_main, grad_psqt_fact, None, None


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


def validate_shard_file(path: str) -> bool:
    try:
        if not os.path.isfile(path) or os.path.getsize(path) < 1024 * 1024:
            return False
        with open(path, "rb") as f:
            mag = f.read(4)
        return mag in (b"BINP", b"\x28\xb5\x2f\xfd", b"NDD1")
    except OSError:
        return False


def safe_download_shard(url: str, dest: str, proc_holder: Optional[List[Optional[subprocess.Popen]]] = None) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(dest)) or ".", exist_ok=True)
    if validate_shard_file(dest):
        return
    part = dest + ".part"
    for attempt in range(2):
        cmd = [
            "curl",
            "-fSL",
            "--retry",
            "8",
            "--retry-all-errors",
            "--retry-delay",
            "5",
            "--connect-timeout",
            "30",
        ]
        if attempt == 0 and os.path.exists(part):
            cmd.extend(["-C", "-"])
        cmd.extend(["-o", part, url])
        p = subprocess.Popen(cmd)
        if proc_holder is not None:
            proc_holder[0] = p
        try:
            rc = p.wait()
        finally:
            if proc_holder is not None and proc_holder[0] is p:
                proc_holder[0] = None
        if rc == 0 and validate_shard_file(part):
            os.replace(part, dest)
            return
        try:
            if os.path.exists(part):
                os.remove(part)
        except OSError:
            pass
        if attempt == 1:
            if rc != 0:
                raise subprocess.CalledProcessError(rc, cmd)
            raise RuntimeError(f"Downloaded shard failed magic/size validation: {url}")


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

    def __init__(self, feeder: ShardedFeederLib, ptr, batch: int, use_cuda: bool, device_index: int = 0, slots: int = 4):
        self.feeder = feeder
        self.ptr = ptr
        self.batch = batch
        self.use_cuda = use_cuda
        self.device_index = device_index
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
            if self.use_cuda:
                torch.cuda.set_device(self.device_index)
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
                if n < self.batch:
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
    """Size-gated resumable background HF shard downloader with atomic validation."""

    def __init__(self, scratch_dir: str, min_free_gib: float = 26.0):
        self.scratch_dir = scratch_dir
        self.min_free_bytes = int(min_free_gib * (1024**3))
        self._thread: Optional[threading.Thread] = None
        self._target_dest: Optional[str] = None
        self._err: Optional[BaseException] = None
        self._proc_holder: List[Optional[subprocess.Popen]] = [None]

    def start(self, url: str, dest: str) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        if validate_shard_file(dest):
            return
        try:
            free = shutil.disk_usage(self.scratch_dir).free
        except OSError:
            free = 0
        if free < self.min_free_bytes:
            return
        self._target_dest = dest
        self._err = None

        def _dl():
            try:
                safe_download_shard(url, dest, self._proc_holder)
            except BaseException as e:
                self._err = e

        self._thread = threading.Thread(target=_dl, daemon=True)
        self._thread.start()

    def wait_and_ensure(self, url: str, dest: str) -> bool:
        if self._thread is not None and self._target_dest == dest:
            self._thread.join()
            self._thread = None
            if self._err is not None:
                print(f"[warn] prefetched shard error ({self._err}); retrying once cleanly", flush=True)
                self._err = None
        if validate_shard_file(dest):
            return True
        try:
            safe_download_shard(url, dest)
            return validate_shard_file(dest)
        except Exception as e:
            print(f"[warn] failed to download shard {url}: {e}; skipping shard safely", flush=True)
            return False

    def close(self) -> None:
        p = self._proc_holder[0]
        if p is not None and p.poll() is None:
            try:
                p.terminate()
            except OSError:
                pass
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)


class C0NNUE06(nn.Module):
    def __init__(
        self,
        inp: int = 24576,
        h1: int = 1024,
        buckets: int = 8,
        use_psqt: bool = True,
        use_factorizer: bool = True,
        use_cuda_kernel: bool = True,
    ):
        super().__init__()
        if h1 <= 0 or (h1 % 32) != 0:
            raise ValueError(f"h1 must be positive and divisible by 32, got {h1}")
        self.inp = inp
        self.king_buckets = max(1, inp // 768)
        self.h1 = h1
        self.half = h1 // 2
        self.buckets = buckets
        self.use_psqt = bool(use_psqt)
        self.use_factorizer = bool(use_factorizer and inp > 768)
        self.use_cuda_kernel = bool(use_cuda_kernel)
        self._cuda_ext = None
        self._fused_cache = [None, None]

        self.w1_main = nn.Parameter(torch.empty(inp, h1))
        self.w1_fact = nn.Parameter(torch.empty(768, h1)) if self.use_factorizer else None
        self.b1 = nn.Parameter(torch.zeros(h1))

        if self.use_psqt:
            self.psqt_main = nn.Parameter(torch.zeros(inp, buckets))
            self.psqt_fact = nn.Parameter(torch.zeros(768, buckets)) if self.use_factorizer else None
        else:
            self.psqt_main = None
            self.psqt_fact = None

        # Flat Tensor Core GEMM layouts for L1 & L2 across all buckets
        self.w_l1 = nn.Parameter(torch.empty(buckets * L1_OUT, h1))
        self.b_l1 = nn.Parameter(torch.zeros(buckets * L1_OUT))
        self.w_l2 = nn.Parameter(torch.empty(buckets * L2_OUT, L2_IN))
        self.b_l2 = nn.Parameter(torch.zeros(buckets * L2_OUT))
        self.w_l3 = nn.Parameter(torch.empty(buckets, L2_OUT))
        self.b_l3 = nn.Parameter(torch.zeros(buckets))

        with torch.no_grad():
            nn.init.normal_(self.w1_main, std=1.0 / math.sqrt(inp))
            if self.w1_fact is not None:
                nn.init.normal_(self.w1_fact, std=0.5 / math.sqrt(768))
            nn.init.normal_(self.w_l1, std=1.0 / math.sqrt(h1))
            nn.init.normal_(self.w_l2, std=1.0 / math.sqrt(L2_IN))
            nn.init.normal_(self.w_l3, std=1.0 / math.sqrt(L2_OUT))

    def attach_cuda_ext(self, ext) -> None:
        self._cuda_ext = ext

    @torch.no_grad()
    def clamp_weights_(self) -> None:
        if self.w1_fact is not None:
            self.w1_fact.clamp_(-FACT_CLIP, FACT_CLIP)
            w_view = self.w1_main.view(self.king_buckets, 768, self.h1)
            eff = (w_view + self.w1_fact.unsqueeze(0)).clamp_(-W1_CLIP, W1_CLIP)
            w_view.copy_(eff - self.w1_fact.unsqueeze(0))
        else:
            self.w1_main.clamp_(-W1_CLIP, W1_CLIP)
        self.b1.clamp_(-B1_CLIP, B1_CLIP)
        if self.psqt_main is not None:
            if self.psqt_fact is not None:
                self.psqt_fact.clamp_(-PSQT_CLIP * 0.5, PSQT_CLIP * 0.5)
                p_view = self.psqt_main.view(self.king_buckets, 768, self.buckets)
                eff_p = (p_view + self.psqt_fact.unsqueeze(0)).clamp_(-PSQT_CLIP, PSQT_CLIP)
                p_view.copy_(eff_p - self.psqt_fact.unsqueeze(0))
            else:
                self.psqt_main.clamp_(-PSQT_CLIP, PSQT_CLIP)
        self.w_l1.clamp_(-W_CLIP, W_CLIP)
        self.w_l2.clamp_(-W_CLIP, W_CLIP)
        self.w_l3.clamp_(-W_CLIP, W_CLIP)
        self._fused_cache[0] = None
        self._fused_cache[1] = None

    def _effective_w1_psqt(self):
        if self.use_factorizer and self.w1_fact is not None:
            w1_eff = (self.w1_main.view(self.king_buckets, 768, self.h1) + self.w1_fact.unsqueeze(0)).reshape(
                self.inp, self.h1
            )
        else:
            w1_eff = self.w1_main
        if self.psqt_main is not None:
            if self.use_factorizer and self.psqt_fact is not None:
                pq_eff = (
                    self.psqt_main.view(self.king_buckets, 768, self.buckets) + self.psqt_fact.unsqueeze(0)
                ).reshape(self.inp, self.buckets)
            else:
                pq_eff = self.psqt_main
        else:
            pq_eff = None
        return w1_eff, pq_eff

    def forward(self, idx_us: torch.Tensor, idx_them: torch.Tensor, bucket_u8: torch.Tensor) -> torch.Tensor:
        bsz = idx_us.size(0)
        bucket = bucket_u8.to(torch.int64)

        if self.use_cuda_kernel and self._cuda_ext is not None and idx_us.is_cuda:
            ft_out, psqt_persp = _FusedFtPairwisePsqtFn.apply(
                idx_us.contiguous(),
                idx_them.contiguous(),
                bucket_u8.contiguous(),
                self.w1_main,
                self.w1_fact,
                self.b1,
                self.psqt_main,
                self.psqt_fact,
                self._cuda_ext,
                self._fused_cache,
            )
            psqt_diff = 0.5 * (psqt_persp[0] - psqt_persp[1]) if self.psqt_main is not None else None
        else:
            w1_eff, pq_eff = self._effective_w1_psqt()
            # Algebraic-factorizer PyTorch fallback (zero 64-col expansion, zero % 768!)
            pad_zero = torch.zeros((1, self.h1), dtype=w1_eff.dtype, device=w1_eff.device)
            w1_pad = torch.cat([w1_eff, pad_zero], dim=0)
            idx_both = torch.cat([idx_us, idx_them], dim=0).to(torch.int32)
            idx_safe = torch.where(idx_both < self.inp, idx_both, self.inp)
            acc_both = (F.embedding_bag(idx_safe, w1_pad, mode="sum", padding_idx=self.inp) + self.b1).clamp(0.0, 1.0)
            acc_us, acc_th = acc_both.split(bsz, dim=0)
            ft_out = torch.cat(
                [acc_us[:, : self.half] * acc_us[:, self.half :], acc_th[:, : self.half] * acc_th[:, self.half :]],
                dim=1,
            )
            if pq_eff is not None:
                pq_pad = torch.cat(
                    [pq_eff, torch.zeros((1, self.buckets), dtype=pq_eff.dtype, device=pq_eff.device)], dim=0
                )
                pq_both = F.embedding_bag(idx_safe, pq_pad, mode="sum", padding_idx=self.inp)
                pq_us, pq_th = pq_both.split(bsz, dim=0)
                b_idx = bucket.unsqueeze(1)
                psqt_diff = 0.5 * (pq_us.gather(1, b_idx).squeeze(1) - pq_th.gather(1, b_idx).squeeze(1))
            else:
                psqt_diff = None

        if not torch.is_autocast_enabled() and ft_out.dtype != self.w_l1.dtype:
            ft_out = ft_out.to(self.w_l1.dtype)

        # Fused Tensor Core GEMM for L1 (B, H1) @ (H1, 8*16) -> gather
        l1_all = F.linear(ft_out, self.w_l1, self.b_l1).view(bsz, self.buckets, L1_OUT)
        l1 = l1_all.gather(1, bucket.view(bsz, 1, 1).expand(-1, 1, L1_OUT)).squeeze(1)

        fwd_skip = l1[:, 15]
        c1 = l1[:, :15].clamp(0.0, 1.0)
        l1_act = torch.cat([F.pad(c1 * c1, (0, 1)), F.pad(c1, (0, 1))], dim=1)

        # Fused Tensor Core GEMM for L2 (B, 32) @ (32, 8*32) -> gather
        l2_all = F.linear(l1_act, self.w_l2, self.b_l2).view(bsz, self.buckets, L2_OUT)
        l2 = l2_all.gather(1, bucket.view(bsz, 1, 1).expand(-1, 1, L2_OUT)).squeeze(1)
        c2 = l2.clamp(0.0, 1.0)
        l2_act = c2 * c2

        # Fused Tensor Core GEMM for L3 (B, 32) @ (32, 8) -> gather + fwd_skip
        l3_all = F.linear(l2_act, self.w_l3, self.b_l3)
        pos_val = l3_all.gather(1, bucket.unsqueeze(1)).squeeze(1) + fwd_skip
        ev_cp = pos_val.float() * float(SCALE)
        if psqt_diff is not None:
            ev_cp = ev_cp + psqt_diff.float()
        return ev_cp


def verify_cuda_kernel(ext, device: torch.device, h1: int = 1024) -> bool:
    """Strict 0.2s mathematical self-test: verifies CUDA forward + ALL backward grads vs PyTorch reference."""
    try:
        torch.manual_seed(1234)
        bsz = 256
        inp = 24576
        buckets = 8
        m_ref = C0NNUE06(inp=inp, h1=h1, buckets=buckets, use_psqt=True, use_factorizer=True, use_cuda_kernel=False).to(device)
        with torch.no_grad():
            nn.init.normal_(m_ref.w1_main, std=0.06)
            nn.init.normal_(m_ref.w1_fact, std=0.04)
            nn.init.normal_(m_ref.b1, mean=0.15, std=0.10)
            nn.init.normal_(m_ref.psqt_main, std=8.0)
            nn.init.normal_(m_ref.psqt_fact, std=4.0)
        m_cu = C0NNUE06(inp=inp, h1=h1, buckets=buckets, use_psqt=True, use_factorizer=True, use_cuda_kernel=True).to(device)
        m_cu.load_state_dict(m_ref.state_dict())
        m_cu.attach_cuda_ext(ext)

        idx_us = torch.full((bsz, 32), inp, dtype=torch.int16, device=device)
        idx_th = torch.full((bsz, 32), inp, dtype=torch.int16, device=device)
        for i in range(bsz):
            n = int(torch.randint(6, 28, (1,)).item())
            idx_us[i, :n] = torch.randint(0, inp, (n,), dtype=torch.int16, device=device)
            idx_th[i, :n] = torch.randint(0, inp, (n,), dtype=torch.int16, device=device)
        bkt = torch.randint(0, buckets, (bsz,), dtype=torch.uint8, device=device)
        target = torch.randn((bsz,), device=device) * 150.0

        y_ref = m_ref(idx_us, idx_th, bkt)
        y_cu = m_cu(idx_us, idx_th, bkt)
        fwd_diff = float((y_ref - y_cu).abs().max().item())

        t_wdl = torch.sigmoid(target / 400.0)
        loss_ref = torch.mean(torch.abs(torch.sigmoid(y_ref / 400.0) - t_wdl).pow(2.6))
        loss_cu = torch.mean(torch.abs(torch.sigmoid(y_cu / 400.0) - t_wdl).pow(2.6))
        loss_ref.backward()
        loss_cu.backward()

        atol = 1e-4
        rtol = 2e-2
        max_g = 0.0
        max_excess = 0.0
        worst_name = ""
        worst_mag = 0.0
        all_ok = True
        for (n1, p1), (_, p2) in zip(m_ref.named_parameters(), m_cu.named_parameters()):
            assert p1.grad is not None and p2.grad is not None, f"missing grad for {n1}"
            d = float((p1.grad - p2.grad).abs().max().item())
            mag = float(p1.grad.abs().max().item())
            tol = atol + rtol * mag
            excess = d / max(tol, 1e-12)
            if not (math.isfinite(d) and d <= tol):
                all_ok = False
            if excess > max_excess:
                max_excess = excess
                max_g = d
                worst_name = n1
                worst_mag = mag
        ok = math.isfinite(fwd_diff) and fwd_diff < 0.10 and all_ok
        print(
            f"CUDA_SELFTEST ({'PASS' if ok else 'FAIL'}): fwd_max_cp_diff={fwd_diff:.5f}, "
            f"worst_grad_diff={max_g:.6f} (param={worst_name}, mag={worst_mag:.6f}, ratio_to_tol={max_excess:.4f})",
            flush=True,
        )
        return ok
    except Exception as e:
        print(f"CUDA_SELFTEST (FAIL): {e}", flush=True)
        return False


def quantize_and_save_v6(model: C0NNUE06, out_path: str) -> bool:
    model.clamp_weights_()
    with torch.no_grad():
        w1_eff, pq_eff = model._effective_w1_psqt()
        w1 = np.clip(w1_eff.detach().cpu().float().numpy(), -W1_CLIP, W1_CLIP)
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
        psqt = np.clip(pq_eff.detach().cpu().float().numpy(), -PSQT_CLIP, PSQT_CLIP) if pq_eff is not None else None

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
            print(f"[warn] quantize_v6: {name} contains NaN/Inf; skipping overwrite!", flush=True)
            return False
    if psqt is not None and not np.isfinite(psqt).all():
        print("[warn] quantize_v6: psqt contains NaN/Inf; skipping overwrite!", flush=True)
        return False

    flags = FLAG_V6_PSQT if model.use_psqt else 0
    w1q = np.clip(np.round(w1 * QA), -32767, 32767).astype("<i2")
    b1q = np.clip(np.round(b1 * QA), -32767, 32767).astype("<i2")
    wl1q = np.clip(np.round(wl1 * QW), -127, 127).astype("<i1")
    bl1q = np.round(bl1 * Q_ACC).astype("<i4")
    wl2q = np.clip(np.round(wl2 * QW), -127, 127).astype("<i1")
    bl2q = np.round(bl2 * Q_ACC).astype("<i4")
    wl3q = np.clip(np.round(wl3 * QW), -127, 127).astype("<i1")
    bl3q = np.round(bl3 * Q_ACC).astype("<i4")
    psqtq = np.clip(np.round(psqt * PSQT_Q), -32767, 32767).astype("<i2") if psqt is not None else None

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
    return True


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
        dev = torch.device(f"cuda:{local_rank}")
        try:
            dist.init_process_group(backend="nccl", device_id=dev)
        except TypeError:
            dist.init_process_group(backend="nccl")
        gloo_pg = dist.new_group(backend="gloo")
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

    # Compile custom CUDA FT kernel ONCE on rank 0, verify forward+backward exactness, share .so across ranks!
    cuda_ext = None
    cuda_ok = False
    if use_cuda and not args.no_cuda_kernel:
        build_dir = os.path.join(args.scratch_dir, "c0nnue06_cuda_ext")
        if is_main:
            cuda_ext = load_c0nnue06_cuda_ext(build_dir=build_dir)
            if cuda_ext is not None:
                cuda_ok = verify_cuda_kernel(cuda_ext, dev, h1=args.h1)
        if world_size > 1:
            flag_t = torch.tensor([1 if cuda_ok else 0], dtype=torch.int32)
            dist.broadcast(flag_t, src=0, group=gloo_pg)
            cuda_ok = int(flag_t.item()) == 1
            if cuda_ok and not is_main:
                cuda_ext = load_c0nnue06_cuda_ext(build_dir=build_dir)
        if not cuda_ok:
            cuda_ext = None

    inp_map = {"ps": 768, "halfk8": 6144, "halfk16": 12288, "halfk32": 24576}
    inp = inp_map[args.features]
    base_model = C0NNUE06(
        inp=inp,
        h1=args.h1,
        buckets=args.buckets,
        use_psqt=not args.no_psqt,
        use_factorizer=not args.no_factorizer,
        use_cuda_kernel=(cuda_ext is not None),
    ).to(dev)
    if cuda_ext is not None:
        base_model.attach_cuda_ext(cuda_ext)

    start_step = 0
    positions_seen = 0
    start_shard_idx = 0
    start_pass_idx = 0
    resume_opt = None
    resume_ema = None
    resume_scaler = None
    if args.resume:
        try:
            ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        except TypeError:
            ckpt = torch.load(args.resume, map_location="cpu")
        base_model.load_state_dict(ckpt["model"])
        resume_opt = ckpt.get("opt")
        resume_ema = ckpt.get("ema")
        resume_scaler = ckpt.get("scaler")
        start_step = int(ckpt.get("step", 0))
        positions_seen = int(ckpt.get("positions_seen", 0))
        start_shard_idx = int(ckpt.get("shard_idx", 0))
        start_pass_idx = int(ckpt.get("pass_idx", 0))
        del ckpt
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
        try:
            from torch.distributed.algorithms.ddp_comm_hooks import default_hooks as ddp_hooks

            ddp_model.register_comm_hook(state=None, hook=ddp_hooks.fp16_compress_hook)
            if is_main:
                print("DDP FP16 gradient compression hook active", flush=True)
        except Exception as e:
            if is_main:
                print(f"DDP FP16 hook unavailable ({e})", flush=True)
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
        del resume_opt

    scaler = torch.amp.GradScaler("cuda", init_scale=512.0, growth_interval=2000, enabled=use_amp)
    if resume_scaler is not None and use_amp:
        scaler.load_state_dict(resume_scaler)
    del resume_scaler

    ema = WeightEMA(base_model, args.ema_decay) if args.ema_decay > 0.0 else None
    if ema is not None and resume_ema is not None:
        ema.load_state_dict(resume_ema, dev)
    del resume_ema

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
    ckpt_seen = 0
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

    def model_is_finite() -> bool:
        with torch.no_grad():
            for p in base_model.parameters():
                if not torch.isfinite(p).all():
                    return False
        return True

    soup_k = max(0, int(getattr(args, "soup_k", 0)))
    soup_sum: Optional[Dict[str, torch.Tensor]] = None
    soup_count = 0
    soup_last_pos = -1
    soup_start_pos = int(target * 0.85) if target > 0 else 0
    soup_interval = max(100_000_000, int(target * 0.15) // max(1, soup_k)) if (target > 0 and soup_k > 0) else 0

    def maybe_add_soup_snapshot(seen_pos: int, force: bool = False) -> None:
        nonlocal soup_sum, soup_count, soup_last_pos
        if not is_main or soup_k <= 1 or target <= 0:
            return
        if seen_pos < soup_start_pos:
            return
        if not force and soup_last_pos >= 0 and (seen_pos - soup_last_pos) < soup_interval:
            return
        if not model_is_finite():
            return
        with torch.no_grad():
            if ema is not None:
                backup = {k: v.detach().clone() for k, v in base_model.state_dict().items()}
                ema.copy_to(base_model)
                snap = {k: v.detach().cpu().float().clone() for k, v in base_model.state_dict().items()}
                base_model.load_state_dict(backup)
            else:
                snap = {k: v.detach().cpu().float().clone() for k, v in base_model.state_dict().items()}
            if soup_sum is None:
                soup_sum = snap
            else:
                for k, v in snap.items():
                    soup_sum[k].add_(v)
            soup_count += 1
            soup_last_pos = seen_pos
            print(f"[soup] captured cooldown snapshot #{soup_count} at pos={seen_pos:,}", flush=True)

    def export_weights(use_soup: bool = False):
        if not is_main:
            return
        if not model_is_finite():
            print("[warn] skipping export_weights: non-finite parameters detected", flush=True)
            return
        if use_soup and soup_sum is not None and soup_count >= 2:
            backup = {k: v.detach().clone() for k, v in base_model.state_dict().items()}
            inv_k = 1.0 / float(soup_count)
            avg_sd = {k: (v * inv_k).to(device=backup[k].device, dtype=backup[k].dtype) for k, v in soup_sum.items()}
            base_model.load_state_dict(avg_sd)
            print(f"[soup] exporting Cooldown Model Soup average of {soup_count} snapshots", flush=True)
            quantize_and_save_v6(base_model, args.out)
            base_model.load_state_dict(backup)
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
        if not model_is_finite():
            print("[warn] skipping save_checkpoint: non-finite parameters detected", flush=True)
            return
        payload = {
            "model": {k: v.detach().cpu().clone() for k, v in base_model.state_dict().items()},
            "ema": ema.state_dict() if ema is not None else None,
            "opt": opt.state_dict(),
            "scaler": scaler.state_dict() if use_amp else None,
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
            f"C0NNUE06 ULTRA streaming: ({inp} -> {args.h1})x2 -> Pairwise({args.h1}) -> 16 -> 32 -> 1 x{args.buckets}b | "
            f"device={dev} (gpus={n_gpus}, amp={use_amp}, custom_cuda={cuda_ext is not None}) | "
            f"psqt={not args.no_psqt} factorizer={base_model.use_factorizer} | "
            f"micro={micro_global_batch} x accum={grad_accum} = eff_batch={eff_global_batch} | "
            f"sharded_feeder={feeder.has_sharded}",
            flush=True,
        )

    micro_i = 0
    opt.zero_grad(set_to_none=True)

    def run_paths(paths: List[str]) -> bool:
        nonlocal step, positions_seen, super_seen, ckpt_seen, micro_i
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
        pref = PinnedRingPrefetcher(feeder, ptr, per_rank_batch, use_cuda, device_index=local_rank, slots=4)
        try:
            model.train()
            t0 = time.perf_counter()
            loss_acc = torch.zeros((), dtype=torch.float64, device=dev)
            seen = 0
            inv_accum = 1.0 / float(grad_accum)
            flags_buf = torch.zeros(2, dtype=torch.int32)

            while True:
                item = pref.get()
                stop_now = (time.perf_counter() >= deadline) or (bool(target) and positions_seen >= target)

                # Lockstep check on EVERY micro-batch (~0.03 ms): mathematically impossible to deadlock on shard EOF!
                if world_size > 1:
                    flags_buf[0] = 0 if (item is not None and not stop_now) else 1
                    flags_buf[1] = 1 if stop_now else 0
                    dist.all_reduce(flags_buf, op=dist.ReduceOp.MAX, group=gloo_pg)
                    if int(flags_buf[1].item()) != 0:
                        if item is not None:
                            pref.release(item[0])
                        return False
                    if int(flags_buf[0].item()) != 0:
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
                # Keep idx_us/idx_them as int16 & ob as uint8 directly (zero extra GPU cast!)
                if use_cuda:
                    fu = fu_h.to(dev, non_blocking=True)
                    ft = ft_h.to(dev, non_blocking=True)
                    ob = ob_h.to(dev, non_blocking=True)
                    yb = yb_h.to(dev, non_blocking=True).to(torch.float32)
                    wb = wb_h.to(dev, non_blocking=True).to(torch.float32) * 0.5
                else:
                    fu = fu_h.clone()
                    ft = ft_h.clone()
                    ob = ob_h.clone()
                    yb = yb_h.to(torch.float32).clone()
                    wb = wb_h.to(torch.float32).clone() * 0.5
                pref.release(slot)

                is_sync_micro = (micro_i + 1) >= grad_accum
                ctx = ddp_model.no_sync() if (ddp_model is not None and not is_sync_micro) else None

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
                ckpt_seen += global_bs
                micro_i += 1

                if is_sync_micro:
                    set_lr(opt, current_lr(step, total_steps))
                    stepped = True
                    if use_amp:
                        scale_before = scaler.get_scale()
                        scaler.step(opt)
                        scaler.update()
                        scale_after = scaler.get_scale()
                        stepped = scale_after >= scale_before
                        scale_cap = 512.0 if world_size > 1 else 2048.0
                        if scale_after > scale_cap:
                            scaler.update(scale_cap)
                    else:
                        opt.step()
                    opt.zero_grad(set_to_none=True)
                    micro_i = 0
                    if stepped:
                        step += 1
                        if (step & 3) == 0 and ema is not None:
                            ema.update(base_model)
                        if (step & 15) == 0:
                            base_model.clamp_weights_()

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
                        if ckpt_seen >= args.checkpoint_every:
                            export_weights()
                            save_checkpoint(step, positions_seen)
                            ckpt_seen = 0
                        maybe_add_soup_snapshot(positions_seen)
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
        prefetcher = AsyncShardPrefetcher(args.scratch_dir, min_free_gib=26.0) if is_main else None
        try:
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
                    shard_ready = True
                    if is_main:
                        assert prefetcher is not None
                        print(f"shard pass={pass_idx} idx={shard_idx}/{len(hf_urls)} {name}", flush=True)
                        shard_ready = prefetcher.wait_and_ensure(url, dest)
                        next_idx = (shard_idx + 1) % len(hf_urls)
                        if len(hf_urls) > 1:
                            next_url = hf_urls[next_idx]
                            next_dest = os.path.join(args.scratch_dir, next_url.rstrip("/").split("/")[-1])
                            prefetcher.start(next_url, next_dest)
                    if world_size > 1:
                        rdy_t = torch.tensor([1 if shard_ready else 0], dtype=torch.int32)
                        dist.broadcast(rdy_t, src=0, group=gloo_pg)
                        shard_ready = int(rdy_t.item()) == 1
                        dist.barrier()
                    if shard_ready:
                        ok = run_paths([dest])
                    if world_size > 1:
                        dist.barrier()
                    if is_main:
                        try:
                            if os.path.exists(dest):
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
        finally:
            if prefetcher is not None:
                prefetcher.close()

    if ema is not None and step > start_step and (step & 3) != 0:
        ema.update(base_model)
    base_model.clamp_weights_()
    maybe_add_soup_snapshot(positions_seen, force=True)
    save_checkpoint(step, positions_seen)
    export_weights(use_soup=True)
    if is_main and args.parity_check:
        print_v6_parity(args.out)
    if world_size > 1 and dist.is_initialized():
        dist.destroy_process_group()


def main() -> None:
    ap = argparse.ArgumentParser(description="Train C0NNUE06 (Bare-Metal CUDA SFNNv9-Class Deep 3-Layer NNUE)")
    ap.add_argument("--features", choices=("ps", "halfk8", "halfk16", "halfk32"), default="halfk32")
    ap.add_argument("--h1", type=int, default=1024)
    ap.add_argument("--buckets", type=int, default=8)
    ap.add_argument("--no-psqt", action="store_true")
    ap.add_argument("--no-factorizer", action="store_true")
    ap.add_argument("--no-cuda-kernel", action="store_true")
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--batch", type=int, default=32768, help="Global micro-batch across all GPUs")
    ap.add_argument("--grad-accum", type=int, default=2, help="Micro-steps per optimizer/AllReduce step")
    ap.add_argument("--lr", type=float, default=1.2e-3)
    ap.add_argument("--lr-min", type=float, default=1.5e-5)
    ap.add_argument("--wdl-lambda", type=float, default=0.72)
    ap.add_argument("--wdl-scale", type=float, default=400.0)
    ap.add_argument("--loss-power", type=float, default=2.6)
    ap.add_argument("--weight-decay", type=float, default=0.005)
    ap.add_argument("--ema-decay", type=float, default=0.995)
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
    ap.add_argument("--checkpoint-every", type=int, default=500_000_000)
    ap.add_argument("--max-hours", type=float, default=11.0)
    ap.add_argument("--feeder-threads", type=int, default=4)
    ap.add_argument("--reservoir", type=int, default=524_288)
    ap.add_argument("--schedule", choices=("wsd", "cosine"), default="wsd")
    ap.add_argument("--warmup-steps", type=int, default=2000)
    ap.add_argument("--decay-frac", type=float, default=0.30)
    ap.add_argument("--checkpoint", default="")
    ap.add_argument("--resume", default="")
    ap.add_argument("--soup-k", type=int, default=5, help="Cooldown Model Soup snapshot count (0/1 disables)")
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
            use_cuda_kernel=False,
        )
        with torch.no_grad():
            nn.init.normal_(m.w1_main, mean=0.06, std=0.22)
            if m.w1_fact is not None:
                nn.init.normal_(m.w1_fact, mean=0.04, std=0.12)
            nn.init.normal_(m.b1, mean=0.10, std=0.15)
            if m.psqt_main is not None:
                nn.init.normal_(m.psqt_main, mean=0.0, std=18.0)
            if m.psqt_fact is not None:
                nn.init.normal_(m.psqt_fact, mean=0.0, std=8.0)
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
