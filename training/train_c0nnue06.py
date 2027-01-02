#!/usr/bin/env python3
"""
Train C0NNUE06 — Stockfish SFNNv9-Class Deep 3-Layer NNUE for Chess0:
  - Feature Transformer: HalfK32 (24,576) -> H1 (i16, QA=255) + 8-Bucket PSQT Bypass
  - Pairwise CReLU Multiplication: CReLU(a[:H1/2]) * CReLU(a[H1/2:]) >> 9  (u8 in [0, 127])
  - Layer 1 (per 8 material buckets): H1 -> 16 (i8, QW=64), neuron 15 = linear skip
  - Dual Activation: SCReLU(l1[:15]) || CReLU(l1[:15]) -> 32 u8s
  - Layer 2 (per 8 material buckets): 32 -> 32 (i8, QW=64, SCReLU)
  - Layer 3 (per 8 material buckets): 32 -> 1 (i8, QW=64) + linear skip + PSQT bypass
  - Supports 2xT4 DDP + AMP + Rust libchess0_feeder.so streaming from test80 manifests
  - Includes bit-exact integer reference mirror `eval_v6_int_white_pov` & `--smoke-export`
"""
from __future__ import annotations

import argparse
import glob
import math
import os
import struct
import sys
import time
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn

from train_c0nnue04 import (
    FeederBatchPrefetcher,
    FeederLib,
    INP_FEATURES,
    PARITY_FENS,
    WeightEMA,
    atomic_torch_save,
    codes_batch_to_features,
    cosine_lr,
    download_shard,
    expand_local_paths,
    fen_to_codes,
    resolve_hf_manifest,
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
W_CLIP = 127.0 / float(QW)
PSQT_CLIP = 1500.0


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


class C0NNUE06(nn.Module):
    def __init__(self, inp: int = 24576, h1: int = 1024, buckets: int = 8, use_psqt: bool = True):
        super().__init__()
        if h1 <= 0 or (h1 % 32) != 0:
            raise ValueError(f"h1 must be positive and divisible by 32, got {h1}")
        self.inp = inp
        self.h1 = h1
        self.half = h1 // 2
        self.buckets = buckets
        self.use_psqt = bool(use_psqt)

        self.emb = nn.EmbeddingBag(inp + 1, h1, mode="sum", padding_idx=inp)
        self.b1 = nn.Parameter(torch.zeros(h1))

        if self.use_psqt:
            self.psqt = nn.EmbeddingBag(inp + 1, buckets, mode="sum", padding_idx=inp)
            with torch.no_grad():
                nn.init.zeros_(self.psqt.weight)
        else:
            self.psqt = None

        # Per-bucket layer stacks: L1 (h1 -> 16), L2 (32 -> 32), L3 (32 -> 1)
        self.w_l1 = nn.Parameter(torch.empty(buckets, h1, L1_OUT))
        self.b_l1 = nn.Parameter(torch.zeros(buckets, L1_OUT))
        self.w_l2 = nn.Parameter(torch.empty(buckets, L2_OUT, L2_IN))
        self.b_l2 = nn.Parameter(torch.zeros(buckets, L2_OUT))
        self.w_l3 = nn.Parameter(torch.empty(buckets, L2_OUT))
        self.b_l3 = nn.Parameter(torch.zeros(buckets))

        with torch.no_grad():
            nn.init.normal_(self.emb.weight, std=1.0 / math.sqrt(inp))
            self.emb.weight[inp].zero_()
            nn.init.normal_(self.w_l1, std=1.0 / math.sqrt(h1))
            nn.init.normal_(self.w_l2, std=1.0 / math.sqrt(L2_IN))
            nn.init.normal_(self.w_l3, std=1.0 / math.sqrt(L2_OUT))

    @torch.no_grad()
    def clamp_weights_(self) -> None:
        self.emb.weight.clamp_(-W1_CLIP, W1_CLIP)
        self.emb.weight[self.inp].zero_()
        self.b1.clamp_(-B1_CLIP, B1_CLIP)
        if self.psqt is not None:
            self.psqt.weight.clamp_(-PSQT_CLIP, PSQT_CLIP)
            self.psqt.weight[self.inp].zero_()
        self.w_l1.clamp_(-W_CLIP, W_CLIP)
        self.w_l2.clamp_(-W_CLIP, W_CLIP)
        self.w_l3.clamp_(-W_CLIP, W_CLIP)

    def forward(self, idx_us: torch.Tensor, idx_them: torch.Tensor, bucket: torch.Tensor) -> torch.Tensor:
        acc_us = (self.emb(idx_us) + self.b1).clamp(0.0, 1.0)
        acc_th = (self.emb(idx_them) + self.b1).clamp(0.0, 1.0)
        # Pairwise CReLU product: (B, h1/2) each -> (B, h1)
        p_us = acc_us[:, : self.half] * acc_us[:, self.half :]
        p_th = acc_th[:, : self.half] * acc_th[:, self.half :]
        ft_out = torch.cat([p_us, p_th], dim=1)

        # L1: (B, h1) @ (B, h1, 16) -> (B, 16)
        wl1 = self.w_l1[bucket]
        bl1 = self.b_l1[bucket]
        l1 = torch.bmm(ft_out.unsqueeze(1), wl1).squeeze(1) + bl1

        fwd_skip = l1[:, 15]
        c1 = l1[:, :15].clamp(0.0, 1.0)
        zeros1 = torch.zeros((l1.size(0), 1), dtype=l1.dtype, device=l1.device)
        l1_act = torch.cat([c1 * c1, zeros1, c1, zeros1], dim=1)  # (B, 32)

        # L2: (B, 32) @ (B, 32, 32)^T -> (B, 32)
        wl2 = self.w_l2[bucket]
        bl2 = self.b_l2[bucket]
        l2 = torch.bmm(l1_act.unsqueeze(1), wl2.transpose(1, 2)).squeeze(1) + bl2
        c2 = l2.clamp(0.0, 1.0)
        l2_act = c2 * c2

        # L3: (B, 32) . (B, 32) + b_l3 + fwd_skip
        wl3 = self.w_l3[bucket]
        bl3 = self.b_l3[bucket]
        pos_val = (l2_act * wl3).sum(dim=1) + bl3 + fwd_skip
        ev_cp = pos_val * float(SCALE)

        if self.psqt is not None:
            pq_us = self.psqt(idx_us).gather(1, bucket.unsqueeze(1)).squeeze(1)
            pq_th = self.psqt(idx_them).gather(1, bucket.unsqueeze(1)).squeeze(1)
            ev_cp = ev_cp + 0.5 * (pq_us - pq_th)
        return ev_cp


def quantize_and_save_v6(model: C0NNUE06, out_path: str) -> None:
    model.clamp_weights_()
    w1 = model.emb.weight[: model.inp].detach().cpu().float().numpy()
    b1 = model.b1.detach().cpu().float().numpy()
    wl1 = model.w_l1.detach().cpu().float().numpy()
    bl1 = model.b_l1.detach().cpu().float().numpy()
    wl2 = model.w_l2.detach().cpu().float().numpy()
    bl2 = model.b_l2.detach().cpu().float().numpy()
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
        psqt = model.psqt.weight[: model.inp].detach().cpu().float().numpy()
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
    print(f"wrote {out_path} ({sz:,} bytes, {sz / (1024 * 1024):.2f} MiB, psqt={model.use_psqt})", flush=True)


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
    torch.manual_seed(args.seed + rank * 1009)
    np.random.seed(args.seed + rank * 1009)

    inp_map = {"ps": 768, "halfk8": 6144, "halfk16": 12288, "halfk32": 24576}
    inp = inp_map[args.features]
    base_model = C0NNUE06(inp=inp, h1=args.h1, buckets=args.buckets, use_psqt=not args.no_psqt).to(dev)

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

    if world_size > 1:
        model: nn.Module = torch.nn.parallel.DistributedDataParallel(
            base_model, device_ids=[local_rank], find_unused_parameters=False
        )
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
    feeder = FeederLib(feeder_lib)
    king_buckets = inp // 768
    local_paths = expand_local_paths(args.binpack) if args.binpack else []
    hf_urls = resolve_hf_manifest(args.hf_manifest) if args.hf_manifest else []
    target = args.total_positions if args.total_positions > 0 else 0
    total_steps = max(1, (target // max(1, args.batch)) if target else 1_000_000)
    step = start_step
    super_seen = 0
    stream_cursor = {"shard_idx": start_shard_idx, "pass_idx": start_pass_idx}

    per_rank_batch = max(1, args.batch // world_size) if world_size > 1 else args.batch
    feeder_threads = max(1, args.feeder_threads // world_size) if world_size > 1 else args.feeder_threads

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
            f"C0NNUE06 streaming: ({inp} -> {args.h1})x2 -> Pairwise({args.h1}) -> 16 -> 32 -> 1 x{args.buckets}b | "
            f"device={dev} (gpus={n_gpus}, amp={use_amp}) | psqt={not args.no_psqt}",
            flush=True,
        )

    def run_paths(paths: List[str]) -> bool:
        nonlocal step, positions_seen, super_seen
        seed = (args.seed + rank * 10007) if world_size > 1 else (args.seed + step)
        ptr = feeder.create(paths, king_buckets, args.buckets, feeder_threads, args.reservoir, seed)
        pref = FeederBatchPrefetcher(feeder, ptr, per_rank_batch, use_cuda)
        try:
            model.train()
            t0 = time.perf_counter()
            loss_acc = torch.zeros((), dtype=torch.float64, device=dev)
            seen = 0
            it = iter(pref)
            while True:
                batch = next(it, None)
                stop_now = (time.perf_counter() >= deadline) or (bool(target) and positions_seen >= target)
                if world_size > 1:
                    flags = torch.tensor(
                        [0 if (batch is not None and not stop_now) else 1, 1 if stop_now else 0],
                        dtype=torch.int32,
                    )
                    dist.all_reduce(flags, op=dist.ReduceOp.MAX, group=gloo_pg)
                    if int(flags[1].item()) != 0:
                        return False
                    if int(flags[0].item()) != 0:
                        break
                else:
                    if stop_now:
                        return False
                    if batch is None:
                        break

                fu_h, ft_h, ob_h, yb_h, wb_h = batch
                fu = fu_h.to(dev, non_blocking=True).to(torch.int32)
                ft = ft_h.to(dev, non_blocking=True).to(torch.int32)
                ob = ob_h.to(dev, non_blocking=True).to(torch.int64)
                yb = yb_h.to(dev, non_blocking=True).to(torch.float32)
                wb = wb_h.to(dev, non_blocking=True).to(torch.float32) * 0.5

                set_lr(opt, current_lr(step, total_steps))
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    pred_cp = model(fu, ft, ob)
                    p_wdl = torch.sigmoid(pred_cp.float() / args.wdl_scale)
                    t_eval = torch.sigmoid(yb / args.wdl_scale)
                    tgt = args.wdl_lambda * t_eval + (1.0 - args.wdl_lambda) * wb
                    loss = torch.mean(torch.abs(p_wdl - tgt).pow(args.loss_power))

                if use_amp:
                    scaler.scale(loss).backward()
                    scaler.step(opt)
                    scaler.update()
                else:
                    loss.backward()
                    opt.step()

                base_model.clamp_weights_()
                if ema is not None and ((step + 1) % 8 == 0):
                    ema.update(base_model)

                bs = int(fu.size(0))
                loss_acc.add_(loss.detach().to(torch.float64) * bs)
                seen += bs
                global_bs = bs * world_size
                positions_seen += global_bs
                super_seen += global_bs
                step += 1

                if super_seen >= args.superbatch_size:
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
                    print(f"download pass={pass_idx} shard={shard_idx} {url} -> {dest}", flush=True)
                    download_shard(url, dest)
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

    save_checkpoint(step, positions_seen)
    export_weights()
    if is_main and args.parity_check:
        print_v6_parity(args.out)
    if world_size > 1 and dist.is_initialized():
        dist.destroy_process_group()


def main() -> None:
    ap = argparse.ArgumentParser(description="Train C0NNUE06 (Stockfish SFNNv9-Class Deep 3-Layer NNUE)")
    ap.add_argument("--features", choices=("ps", "halfk8", "halfk16", "halfk32"), default="halfk32")
    ap.add_argument("--h1", type=int, default=1024)
    ap.add_argument("--buckets", type=int, default=8)
    ap.add_argument("--no-psqt", action="store_true")
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--batch", type=int, default=16384)
    ap.add_argument("--lr", type=float, default=1.0e-3)
    ap.add_argument("--lr-min", type=float, default=2.0e-5)
    ap.add_argument("--wdl-lambda", type=float, default=0.70)
    ap.add_argument("--wdl-scale", type=float, default=400.0)
    ap.add_argument("--loss-power", type=float, default=2.6)
    ap.add_argument("--weight-decay", type=float, default=0.001)
    ap.add_argument("--ema-decay", type=float, default=0.999)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="c0nnue06.bin")
    ap.add_argument("--parity-check", action="store_true")
    ap.add_argument("--smoke-export", default="", help="Export deterministic random C0NNUE06 net for bit-exact parity gate")
    ap.add_argument("--hf-manifest", default="", help='HF URLs or preset "test80-ft" / "test80-9b"')
    ap.add_argument("--binpack", default="", help="comma/glob local .binpack or .binpack.zst")
    ap.add_argument("--feeder-lib", default="", help="path to libchess0_feeder.so")
    ap.add_argument("--scratch-dir", default="/kaggle/tmp/hf_shards")
    ap.add_argument("--total-positions", type=int, default=0)
    ap.add_argument("--superbatch-size", type=int, default=100_000_000)
    ap.add_argument("--max-hours", type=float, default=11.2)
    ap.add_argument("--feeder-threads", type=int, default=4)
    ap.add_argument("--reservoir", type=int, default=1_048_576)
    ap.add_argument("--schedule", choices=("wsd", "cosine"), default="wsd")
    ap.add_argument("--warmup-steps", type=int, default=2000)
    ap.add_argument("--decay-frac", type=float, default=0.20)
    ap.add_argument("--checkpoint", default="")
    ap.add_argument("--resume", default="")
    args = ap.parse_args()

    if args.smoke_export:
        torch.manual_seed(args.seed)
        inp_map = {"ps": 768, "halfk8": 6144, "halfk16": 12288, "halfk32": 24576}
        m = C0NNUE06(inp=inp_map[args.features], h1=args.h1, buckets=args.buckets, use_psqt=not args.no_psqt)
        with torch.no_grad():
            # Non-trivial biases & PSQT so every layer, skip, and PSQT path is exercised in parity!
            nn.init.normal_(m.emb.weight, mean=0.08, std=0.25)
            m.emb.weight[m.inp].zero_()
            nn.init.normal_(m.b1, mean=0.12, std=0.15)
            if m.psqt is not None:
                nn.init.normal_(m.psqt.weight, mean=0.0, std=25.0)
                m.psqt.weight[m.inp].zero_()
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
