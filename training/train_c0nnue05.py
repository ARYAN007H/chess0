#!/usr/bin/env python3
"""
Chess0 Phase 6 — C0NNUE05 Multi-Task Trainer (Dual Eval + Learned Volatility Head + Linear PSQT Bypass).

Key innovations over C0NNUE04:
  1. Incremental Linear PSQT Bypass (`psqt[inp, buckets]` quantized at PSQT_Q=16):
     Captures coarse material & piece-square geometry linearly so L1 SCReLU neurons focus
     100% on king safety, pawn chains, and tactical coordination.
  2. Learned Tactical Volatility / Sharpness Head (`w2_vol`, `b2_vol`, `VOL_SCALE=200`):
     Trained directly on NDD2 self-play search swings `|deep_cp - static_cp|` with SmoothL1
     loss, sharing the L1 feature transformer and executing in the same SIMD register pass.
  3. Zero-Cold-Start Warm Initialization (`--init-from-v4-bin`):
     Loads any proven C0NNUE04 release binary bit-exactly into `(w1, b1, w2_eval, b2_eval)`,
     zero-initializes `psqt`, and small-initializes `w2_vol` so step 0 starts at champion Elo!
"""

from __future__ import annotations

import argparse
import datetime
import glob
import math
import os
import struct
import time
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from train_c0nnue04 import (
    B1_CLIP,
    FEATURE_INP,
    INP_FEATURES,
    PARITY_FENS,
    QA,
    QB,
    SCALE,
    W1_CLIP,
    W2_CLIP,
    FeederBatchPrefetcher,
    FeederLib,
    WeightEMA,
    atomic_torch_save,
    codes_batch_to_features,
    cosine_lr,
    download_shard,
    expand_local_paths,
    fen_to_codes,
    load_v4_bin,
    resolve_hf_manifest,
    set_lr,
    wsd_lr,
)

MAGIC_V5 = b"C0NNUE05"
FLAG_VOL_HEAD = 1
FLAG_PSQT = 2
PSQT_Q = 16
PSQT_CLIP = 1800.0
VOL_SCALE = 200
VOL_TARGET_CAP = 250.0


def div_round_int(num: int, den: int) -> int:
    two_den = den * 2
    adj = num * 2 + den
    if adj >= 0:
        return adj // two_den
    return -((-adj + two_den - 1) // two_den)


def load_ndd_dataset(
    paths: List[str], features: str, buckets: int, max_positions: int = 0
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Loads mixed NDD1 (36B) and NDD2 (40B with static_eval + swing_cp) binary files."""
    metas = []
    for p in paths:
        with open(p, "rb") as f:
            hdr = f.read(8)
        if len(hdr) < 8 or hdr[:4] not in (b"NDD1", b"NDD2"):
            raise ValueError(f"{p}: expected NDD1 or NDD2 magic")
        is_v2 = hdr[:4] == b"NDD2"
        rec_sz = 40 if is_v2 else 36
        n = min(struct.unpack("<I", hdr[4:8])[0], (os.path.getsize(p) - 8) // rec_sz)
        metas.append((p, is_v2, rec_sz, n))

    total = sum(m[3] for m in metas)
    if max_positions > 0:
        total = min(total, max_positions)
    if total <= 0:
        raise SystemExit("dataset has 0 records")

    feat_us = np.empty((total, 32), dtype=np.uint16)
    feat_them = np.empty((total, 32), dtype=np.uint16)
    out_bkt = np.empty(total, dtype=np.uint8)
    cp = np.empty(total, dtype=np.float32)
    wdl = np.empty(total, dtype=np.float32)
    swing = np.zeros(total, dtype=np.float32)
    has_swing = np.zeros(total, dtype=np.float32)

    cursor = 0
    chunk = 200_000
    for p, is_v2, rec_sz, cnt in metas:
        take_file = min(cnt, total - cursor)
        if take_file <= 0:
            break
        with open(p, "rb") as f:
            f.seek(8)
            left = take_file
            while left > 0:
                m = min(left, chunk)
                raw = np.frombuffer(f.read(m * rec_sz), dtype=np.uint8).reshape(m, rec_sz)
                stm = raw[:, 0]
                packed = raw[:, 1:33]
                codes = np.empty((m, 64), dtype=np.uint8)
                codes[:, 0::2] = packed & 0x0F
                codes[:, 1::2] = (packed >> 4) & 0x0F
                fu, ft, ob = codes_batch_to_features(codes, stm, features, buckets)

                sl = slice(cursor, cursor + m)
                feat_us[sl] = fu
                feat_them[sl] = ft
                out_bkt[sl] = ob
                cp[sl] = raw[:, 33:35].copy().view("<i2").ravel().astype(np.float32)
                wdl[sl] = raw[:, 35].astype(np.float32) * 0.5
                if is_v2:
                    sw = raw[:, 38:40].copy().view("<u2").ravel().astype(np.float32)
                    swing[sl] = np.minimum(sw, VOL_TARGET_CAP)
                    has_swing[sl] = 1.0
                cursor += m
                left -= m

    return feat_us, feat_them, out_bkt, cp, wdl, swing, has_swing


class C0NNUE05(nn.Module):
    def __init__(
        self,
        inp: int,
        h1: int,
        buckets: int = 8,
        use_psqt: bool = True,
        use_vol: bool = True,
    ):
        super().__init__()
        self.inp = inp
        self.h1 = h1
        self.buckets = buckets
        self.use_psqt = bool(use_psqt)
        self.use_vol = bool(use_vol)

        self.emb = nn.EmbeddingBag(inp + 1, h1, mode="sum", padding_idx=inp)
        self.b1 = nn.Parameter(torch.zeros(h1))
        self.w2 = nn.Parameter(torch.zeros(buckets, 2 * h1))
        self.b2 = nn.Parameter(torch.zeros(buckets))

        with torch.no_grad():
            nn.init.normal_(self.emb.weight, std=1.0 / math.sqrt(inp))
            self.emb.weight[inp].zero_()
            nn.init.normal_(self.w2, std=1.0 / math.sqrt(2 * h1))

        if self.use_psqt:
            self.psqt = nn.EmbeddingBag(inp + 1, buckets, mode="sum", padding_idx=inp)
            with torch.no_grad():
                nn.init.zeros_(self.psqt.weight)
        else:
            self.psqt = None

        if self.use_vol:
            self.w2_vol = nn.Parameter(torch.zeros(buckets, 2 * h1))
            self.b2_vol = nn.Parameter(torch.full((buckets,), 35.0 / float(VOL_SCALE)))
            with torch.no_grad():
                nn.init.normal_(self.w2_vol, std=0.25 / math.sqrt(2 * h1))
        else:
            self.w2_vol = None
            self.b2_vol = None

    @torch.no_grad()
    def init_from_v4_bin(self, bin_path: str) -> None:
        inp, h1, buckets, qa, qb, scale, w1, b1, w2, b2 = load_v4_bin(bin_path)
        if inp != self.inp or h1 != self.h1 or buckets != self.buckets:
            raise SystemExit(
                f"--init-from-v4-bin shape mismatch: bin=({inp},{h1},{buckets}) "
                f"model=({self.inp},{self.h1},{self.buckets})"
            )
        if qa != QA or qb != QB or scale != SCALE:
            raise SystemExit("quantization mismatch in --init-from-v4-bin")
        dev = self.emb.weight.device
        self.emb.weight[:inp].copy_(torch.from_numpy(w1.astype(np.float32) / float(QA)).to(dev))
        self.emb.weight[inp].zero_()
        self.b1.copy_(torch.from_numpy(b1.astype(np.float32) / float(QA)).to(dev))
        self.w2.copy_(torch.from_numpy(w2.astype(np.float32) / float(QB)).to(dev))
        self.b2.copy_(torch.from_numpy(b2.astype(np.float32) / float(QA * QB)).to(dev))
        if self.psqt is not None:
            self.psqt.weight.zero_()

    @torch.no_grad()
    def clamp_weights_(self) -> None:
        self.emb.weight.clamp_(-W1_CLIP, W1_CLIP)
        self.emb.weight[self.inp].zero_()
        self.b1.clamp_(-B1_CLIP, B1_CLIP)
        self.w2.clamp_(-W2_CLIP, W2_CLIP)
        if self.psqt is not None:
            self.psqt.weight.clamp_(-PSQT_CLIP, PSQT_CLIP)
            self.psqt.weight[self.inp].zero_()
        if self.w2_vol is not None:
            self.w2_vol.clamp_(-W2_CLIP, W2_CLIP)

    def forward(
        self, idx_us: torch.Tensor, idx_them: torch.Tensor, bucket: torch.Tensor
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        acc_us = self.emb(idx_us) + self.b1
        acc_them = self.emb(idx_them) + self.b1
        act_us = acc_us.clamp(0.0, 1.0)
        act_us = act_us * act_us
        act_them = acc_them.clamp(0.0, 1.0)
        act_them = act_them * act_them
        h = torch.cat([act_us, act_them], dim=1)

        ev = (h * self.w2[bucket]).sum(dim=1) + self.b2[bucket]
        ev_cp = ev * float(SCALE)
        if self.psqt is not None:
            pq_us = self.psqt(idx_us).gather(1, bucket.unsqueeze(1)).squeeze(1)
            pq_th = self.psqt(idx_them).gather(1, bucket.unsqueeze(1)).squeeze(1)
            ev_cp = ev_cp + 0.5 * (pq_us - pq_th)

        vol_cp = None
        if self.w2_vol is not None and self.b2_vol is not None:
            vol = (h * self.w2_vol[bucket]).sum(dim=1) + self.b2_vol[bucket]
            vol_cp = vol * float(VOL_SCALE)
        return ev_cp, vol_cp


def quantize_and_save_v5(model: C0NNUE05, out_path: str) -> None:
    model.clamp_weights_()
    w1 = model.emb.weight[: model.inp].detach().cpu().float().numpy()
    b1 = model.b1.detach().cpu().float().numpy()
    w2 = model.w2.detach().cpu().float().numpy()
    b2 = model.b2.detach().cpu().float().numpy()

    flags = (FLAG_VOL_HEAD if model.use_vol else 0) | (FLAG_PSQT if model.use_psqt else 0)
    w1q = np.clip(np.round(w1 * QA), -32767, 32767).astype("<i2")
    b1q = np.clip(np.round(b1 * QA), -32767, 32767).astype("<i2")
    w2q = np.clip(np.round(w2 * QB), -127, 127).astype("<i2")
    b2q = np.round(b2 * (QA * QB)).astype("<i4")

    blob = bytearray()
    blob += MAGIC_V5
    blob += struct.pack(
        "<IIIhhhHi", model.inp, model.h1, model.buckets, QA, QB, SCALE, flags, VOL_SCALE
    )
    blob += w1q.tobytes()
    blob += b1q.tobytes()

    if model.use_psqt and model.psqt is not None:
        pq = model.psqt.weight[: model.inp].detach().cpu().float().numpy()
        pqq = np.clip(np.round(pq * PSQT_Q), -32767, 32767).astype("<i2")
        blob += pqq.tobytes()

    blob += w2q.tobytes()
    blob += b2q.tobytes()

    if model.use_vol and model.w2_vol is not None and model.b2_vol is not None:
        w2v = model.w2_vol.detach().cpu().float().numpy()
        b2v = model.b2_vol.detach().cpu().float().numpy()
        w2vq = np.clip(np.round(w2v * QB), -127, 127).astype("<i2")
        b2vq = np.round(b2v * (QA * QB)).astype("<i4")
        blob += w2vq.tobytes()
        blob += b2vq.tobytes()

    d = os.path.dirname(out_path)
    if d:
        os.makedirs(d, exist_ok=True)
    tmp = out_path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(blob)
    os.replace(tmp, out_path)
    print(
        f"saved C0NNUE05 -> {out_path} ({len(blob) / 1024:.1f} KB, "
        f"in={model.inp} h1={model.h1} buckets={model.buckets} flags={flags} "
        f"QA={QA} QB={QB} SCALE={SCALE} VOL_SCALE={VOL_SCALE})"
    )


def load_v5_bin(path: str):
    raw = open(path, "rb").read()
    assert raw[:8] == MAGIC_V5, f"bad magic {raw[:8]!r}"
    inp, h1, buckets, qa, qb, scale, flags, vol_scale = struct.unpack("<IIIhhhHi", raw[8:32])
    has_vol = (flags & FLAG_VOL_HEAD) != 0
    has_psqt = (flags & FLAG_PSQT) != 0
    off = 32
    w1 = np.frombuffer(raw, "<i2", inp * h1, off).reshape(inp, h1)
    off += inp * h1 * 2
    b1 = np.frombuffer(raw, "<i2", h1, off)
    off += h1 * 2
    psqt = None
    if has_psqt:
        psqt = np.frombuffer(raw, "<i2", inp * buckets, off).reshape(inp, buckets)
        off += inp * buckets * 2
    w2 = np.frombuffer(raw, "<i2", buckets * 2 * h1, off).reshape(buckets, 2 * h1)
    off += buckets * 2 * h1 * 2
    b2 = np.frombuffer(raw, "<i4", buckets, off)
    off += buckets * 4
    w2_vol = b2_vol = None
    if has_vol:
        w2_vol = np.frombuffer(raw, "<i2", buckets * 2 * h1, off).reshape(buckets, 2 * h1)
        off += buckets * 2 * h1 * 2
        b2_vol = np.frombuffer(raw, "<i4", buckets, off)
        off += buckets * 4
    assert off == len(raw), f"trailing bytes: {off} != {len(raw)}"
    return inp, h1, buckets, qa, qb, scale, flags, vol_scale, w1, b1, psqt, w2, b2, w2_vol, b2_vol


def eval_v5_int_white_pov(bin_path: str, fen: str) -> Tuple[int, int]:
    """Bit-exact Python mirror of rust/chess0-rs/src/nnue.rs eval_v5_bucket."""
    inp, h1, buckets, qa, qb, scale, flags, vol_scale, w1, b1, psqt, w2, b2, w2_vol, b2_vol = load_v5_bin(bin_path)
    features = INP_FEATURES[inp]
    codes, stm = fen_to_codes(fen)
    assert codes is not None
    fu, ft, ob = codes_batch_to_features(codes[None, :], np.array([stm], dtype=np.uint8), features, buckets)
    us_idx = fu[0][fu[0] < inp]
    th_idx = ft[0][ft[0] < inp]
    bkt = int(ob[0])

    acc_us = b1.astype(np.int64) + w1[us_idx].astype(np.int64).sum(axis=0)
    acc_th = b1.astype(np.int64) + w1[th_idx].astype(np.int64).sum(axis=0)
    c_us = np.clip(acc_us, 0, qa)
    c_th = np.clip(acc_th, 0, qa)

    den = qa * qa * qb
    ev_tot = int(
        (c_us * w2[bkt, :h1].astype(np.int64) * c_us).sum()
        + (c_th * w2[bkt, h1:].astype(np.int64) * c_th).sum()
        + int(b2[bkt]) * qa
    )
    ev_stm = div_round_int(ev_tot * scale, den)
    if psqt is not None:
        pq_us = int(psqt[us_idx, bkt].astype(np.int64).sum())
        pq_th = int(psqt[th_idx, bkt].astype(np.int64).sum())
        ev_stm += div_round_int(pq_us - pq_th, 2 * PSQT_Q)

    vol_cp = -1
    if w2_vol is not None and b2_vol is not None:
        v_tot = int(
            (c_us * w2_vol[bkt, :h1].astype(np.int64) * c_us).sum()
            + (c_th * w2_vol[bkt, h1:].astype(np.int64) * c_th).sum()
            + int(b2_vol[bkt]) * qa
        )
        vol_cp = max(0, min(250, div_round_int(v_tot * vol_scale, den)))

    ev_wpov = ev_stm if stm == 0 else -ev_stm
    return ev_wpov, vol_cp


def adamw_param_groups_v5(model: nn.Module, weight_decay: float):
    decay, nodecay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("b1") or name.startswith("b2") or name.endswith(".bias"):
            nodecay.append(p)
        else:
            decay.append(p)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": nodecay, "weight_decay": 0.0},
    ]


def default_feeder_lib() -> str:
    here = os.path.dirname(os.path.abspath(__file__))
    cand = os.path.join(here, "binpack-feeder", "target", "release", "libchess0_feeder.so")
    return cand if os.path.isfile(cand) else ""


def sample_ndd2_batch(
    fu: np.ndarray,
    ft: np.ndarray,
    ob: np.ndarray,
    cp: np.ndarray,
    wdl: np.ndarray,
    swing: np.ndarray,
    n: int,
    pin_memory: bool,
):
    idx = np.random.randint(0, len(cp), size=n)
    t_fu = torch.from_numpy(fu[idx].view(np.int16).copy())
    t_ft = torch.from_numpy(ft[idx].view(np.int16).copy())
    t_ob = torch.from_numpy(ob[idx].copy())
    t_cp = torch.from_numpy(cp[idx].astype(np.float32, copy=True))
    t_wdl = torch.from_numpy(wdl[idx].astype(np.float32, copy=True))
    t_sw = torch.from_numpy(swing[idx].astype(np.float32, copy=True))
    t_hs = torch.ones(n, dtype=torch.float32)
    if pin_memory:
        t_fu = t_fu.pin_memory()
        t_ft = t_ft.pin_memory()
        t_ob = t_ob.pin_memory()
        t_cp = t_cp.pin_memory()
        t_wdl = t_wdl.pin_memory()
        t_sw = t_sw.pin_memory()
        t_hs = t_hs.pin_memory()
    return t_fu, t_ft, t_ob, t_cp, t_wdl, t_sw, t_hs


def print_v5_parity(bin_path: str) -> None:
    for fen in PARITY_FENS:
        ev_wpov, vol_cp = eval_v5_int_white_pov(bin_path, fen)
        print(f"PY_PARITY {ev_wpov} | {fen}")
        if vol_cp >= 0:
            print(f"PY_PARITY_VOL {vol_cp} | {fen}")


def train_local(args) -> None:
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    paths: List[str] = []
    for p in [x.strip() for x in args.data.split(",") if x.strip()]:
        m = sorted(glob.glob(p, recursive=True))
        paths.extend(m if m else [p])

    fu, ft, ob, cp, wdl, swing, has_swing = load_ndd_dataset(
        paths, args.features, args.buckets, args.max_positions
    )
    n = len(cp)
    inp = FEATURE_INP[args.features]
    model = C0NNUE05(
        inp=inp,
        h1=args.h1,
        buckets=args.buckets,
        use_psqt=not args.no_psqt,
        use_vol=not args.no_vol,
    ).to(dev)
    if args.init_from_v4_bin:
        model.init_from_v4_bin(args.init_from_v4_bin)
        print(f"warm-started C0NNUE05 from C0NNUE04 binary: {args.init_from_v4_bin}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    ema = WeightEMA(model, args.ema_decay) if args.ema_decay > 0.0 else None

    steps_per_ep = max(1, (n + args.batch - 1) // args.batch)
    total_steps = args.epochs * steps_per_ep
    step = 0
    t0 = time.perf_counter()

    for ep in range(1, args.epochs + 1):
        perm = np.random.permutation(n)
        ev_sum = vol_sum = 0.0
        vol_batches = 0
        model.train()
        for start in range(0, n, args.batch):
            sl = perm[start : start + args.batch]
            bfu = torch.from_numpy(fu[sl].astype(np.int64)).to(dev)
            bft = torch.from_numpy(ft[sl].astype(np.int64)).to(dev)
            bob = torch.from_numpy(ob[sl].astype(np.int64)).to(dev)
            bcp = torch.from_numpy(cp[sl]).to(dev)
            bwdl = torch.from_numpy(wdl[sl]).to(dev)
            bsw = torch.from_numpy(swing[sl]).to(dev)
            bhs = torch.from_numpy(has_swing[sl]).to(dev)

            set_lr(opt, cosine_lr(step, total_steps, args.lr, args.lr_min))
            opt.zero_grad(set_to_none=True)
            pred_cp, pred_vol = model(bfu, bft, bob)

            p_wdl = torch.sigmoid(pred_cp / args.wdl_scale)
            t_eval = torch.sigmoid(bcp / args.wdl_scale)
            tgt = args.wdl_lambda * t_eval + (1.0 - args.wdl_lambda) * bwdl
            ev_loss = torch.mean(torch.abs(p_wdl - tgt).pow(args.loss_power))

            loss = ev_loss
            if pred_vol is not None and float(bhs.sum().item()) > 0.0:
                v_err = F.smooth_l1_loss(pred_vol / VOL_TARGET_CAP, bsw / VOL_TARGET_CAP, reduction="none")
                vol_loss = (v_err * bhs).sum() / bhs.sum().clamp_min(1.0)
                loss = loss + args.vol_weight * vol_loss
                vol_sum += float(vol_loss.item())
                vol_batches += 1

            loss.backward()
            opt.step()
            model.clamp_weights_()
            if ema is not None:
                ema.update(model)
            ev_sum += float(ev_loss.item())
            step += 1

        print(
            f"ep {ep}/{args.epochs} | ev_loss={ev_sum / steps_per_ep:.6f} | "
            f"vol_loss={vol_sum / max(1, vol_batches):.6f} | {time.perf_counter() - t0:.1f}s"
        )

    if ema is not None:
        ema.copy_to(model)
    quantize_and_save_v5(model, args.out)
    if args.parity_check:
        print_v5_parity(args.out)


def train_streaming(args) -> None:
    WORLD_SIZE = int(os.environ.get("WORLD_SIZE", "1"))
    RANK = int(os.environ.get("RANK", "0"))
    LOCAL_RANK = int(os.environ.get("LOCAL_RANK", "0"))
    is_main = RANK == 0

    np.random.seed(args.seed + RANK * 10007)
    torch.manual_seed(args.seed + RANK * 10007)

    use_cuda = torch.cuda.is_available()
    n_gpus = torch.cuda.device_count() if use_cuda else 0
    if WORLD_SIZE > 1:
        torch.cuda.set_device(LOCAL_RANK)
        dist.init_process_group("nccl", timeout=datetime.timedelta(minutes=30))
        dev = torch.device(f"cuda:{LOCAL_RANK}")
    else:
        dev = torch.device("cuda:0" if use_cuda else "cpu")
    gloo_pg = None
    if use_cuda:
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
    if WORLD_SIZE > 1:
        gloo_pg = dist.new_group(backend="gloo", timeout=datetime.timedelta(minutes=30))

    inp = FEATURE_INP[args.features]
    base_model = C0NNUE05(
        inp=inp,
        h1=args.h1,
        buckets=args.buckets,
        use_psqt=not args.no_psqt,
        use_vol=not args.no_vol,
    ).to(dev)
    if args.init_from_v4_bin and not args.resume:
        base_model.init_from_v4_bin(args.init_from_v4_bin)
        if is_main:
            print(f"warm-started C0NNUE05 from C0NNUE04 binary: {args.init_from_v4_bin}")

    start_step = 0
    positions_seen = 0
    start_shard_idx = 0
    start_pass_idx = 0
    resume_opt = None
    resume_ema = None
    if args.resume:
        ckpt = torch.load(args.resume, map_location=dev)
        if isinstance(ckpt, dict) and "model" in ckpt:
            base_model.load_state_dict(ckpt["model"])
            resume_opt = ckpt.get("opt")
            resume_ema = ckpt.get("ema")
            start_step = int(ckpt.get("step", 0))
            positions_seen = int(ckpt.get("positions_seen", 0))
            start_shard_idx = int(ckpt.get("shard_idx", 0))
            start_pass_idx = int(ckpt.get("pass_idx", 0))
        else:
            base_model.load_state_dict(ckpt)
        if is_main:
            print(f"resumed checkpoint: {args.resume}")

    if WORLD_SIZE > 1:
        model: nn.Module = torch.nn.parallel.DistributedDataParallel(
            base_model, device_ids=[LOCAL_RANK], find_unused_parameters=False
        )
    else:
        model = nn.DataParallel(base_model) if n_gpus > 1 else base_model

    adamw_kwargs = dict(lr=args.lr, betas=(0.9, 0.999))
    if use_cuda:
        try:
            opt = torch.optim.AdamW(
                adamw_param_groups_v5(base_model, args.weight_decay),
                fused=True,
                **adamw_kwargs,
            )
        except (TypeError, RuntimeError):
            opt = torch.optim.AdamW(
                adamw_param_groups_v5(base_model, args.weight_decay),
                **adamw_kwargs,
            )
    else:
        opt = torch.optim.AdamW(
            adamw_param_groups_v5(base_model, args.weight_decay),
            **adamw_kwargs,
        )
    if resume_opt is not None:
        opt.load_state_dict(resume_opt)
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

    ndd2 = None
    if args.ndd2_vol:
        ndd2 = load_ndd_dataset([args.ndd2_vol], args.features, args.buckets, 0)
        if is_main:
            print(f"loaded NDD2 volatility corpus: {len(ndd2[3]):,} positions from {args.ndd2_vol}")

    per_rank_batch = max(1, args.batch // WORLD_SIZE) if WORLD_SIZE > 1 else args.batch
    feeder_threads = max(1, args.feeder_threads // WORLD_SIZE) if WORLD_SIZE > 1 else args.feeder_threads
    vol_batch = 0
    main_batch = per_rank_batch
    if ndd2 is not None and 0.0 < args.vol_mix_ratio < 0.95:
        vol_batch = max(1, int(round(per_rank_batch * args.vol_mix_ratio)))
        main_batch = max(1, per_rank_batch - vol_batch)
        if is_main:
            print(
                f"NDD2 vol mix active: main_batch={main_batch} + vol_batch={vol_batch} "
                f"ratio={args.vol_mix_ratio:.3f} per rank"
            )

    def current_lr(step_i: int, total: int) -> float:
        if args.schedule == "cosine":
            return cosine_lr(step_i, total, args.lr, args.lr_min)
        return wsd_lr(step_i, total, args.warmup_steps, args.decay_frac, args.lr, args.lr_min)

    def ddp_any_flag(flag: bool) -> bool:
        if WORLD_SIZE <= 1:
            return flag
        t = torch.tensor([1 if flag else 0], dtype=torch.int32)
        dist.all_reduce(t, op=dist.ReduceOp.MAX, group=gloo_pg)
        return int(t.item()) != 0

    def train_step(fu, ft, ob, yb, wb, sw, hs, split_at: int):
        fu = fu.to(dev, non_blocking=True)
        ft = ft.to(dev, non_blocking=True)
        ob = ob.to(dev, non_blocking=True)
        yb = yb.to(dev, non_blocking=True)
        wb = wb.to(dev, non_blocking=True)
        sw = sw.to(dev, non_blocking=True)
        hs = hs.to(dev, non_blocking=True)
        if fu.dtype != torch.int32 and fu.dtype != torch.int64:
            fu = fu.to(torch.int32)
        if ft.dtype != torch.int32 and ft.dtype != torch.int64:
            ft = ft.to(torch.int32)
        if ob.dtype != torch.int64:
            ob = ob.to(torch.int64)
        if yb.dtype != torch.float32:
            yb = yb.to(torch.float32)
        if wb.dtype != torch.float32:
            wb = wb.to(torch.float32)
        set_lr(opt, current_lr(step, total_steps))
        opt.zero_grad(set_to_none=True)
        pred_cp, pred_vol = model(fu, ft, ob)
        p_wdl = torch.sigmoid(pred_cp / args.wdl_scale)
        t_eval = torch.sigmoid(yb / args.wdl_scale)
        tgt = args.wdl_lambda * t_eval + (1.0 - args.wdl_lambda) * wb
        elem = torch.abs(p_wdl - tgt).pow(args.loss_power)
        ev_loss = elem.mean()
        loss = ev_loss
        vol_loss = torch.zeros((), device=dev)
        if pred_vol is not None and float(hs.sum().item()) > 0.0:
            v_err = F.smooth_l1_loss(pred_vol / VOL_TARGET_CAP, sw / VOL_TARGET_CAP, reduction="none")
            vol_loss = (v_err * hs).sum() / hs.sum().clamp_min(1.0)
            loss = loss + args.vol_weight * vol_loss
        loss.backward()
        opt.step()
        base_model.clamp_weights_()
        if ema is not None and ((step + 1) % 8 == 0):
            ema.update(base_model)
        if 0 < split_at < elem.size(0):
            main_ev = elem[:split_at].detach().mean()
            ndd2_ev = elem[split_at:].detach().mean()
        else:
            main_ev = ev_loss.detach()
            ndd2_ev = ev_loss.detach()
        return ev_loss.detach(), main_ev, ndd2_ev, vol_loss.detach(), int(fu.size(0))

    def export_weights():
        if not is_main:
            return
        if ema is not None:
            backup = {k: v.detach().clone() for k, v in base_model.state_dict().items()}
            ema.copy_to(base_model)
            quantize_and_save_v5(base_model, args.out)
            base_model.load_state_dict(backup)
        else:
            quantize_and_save_v5(base_model, args.out)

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
            f"C0NNUE05 streaming: ({inp} -> {args.h1})x2 -> {args.buckets} buckets | "
            f"device={dev} (gpus={n_gpus}) | psqt={not args.no_psqt} vol={not args.no_vol}"
        )

    def run_paths(paths: List[str]) -> bool:
        nonlocal step, positions_seen, super_seen
        seed = (args.seed + RANK * 10007) if WORLD_SIZE > 1 else (args.seed + step)
        ptr = feeder.create(paths, king_buckets, args.buckets, feeder_threads, args.reservoir, seed)
        pref = FeederBatchPrefetcher(feeder, ptr, main_batch, use_cuda)
        try:
            model.train()
            t0 = time.perf_counter()
            main_acc = torch.zeros((), dtype=torch.float64, device=dev)
            ndd2_acc = torch.zeros((), dtype=torch.float64, device=dev)
            vol_acc = torch.zeros((), dtype=torch.float64, device=dev)
            seen = 0
            main_seen = 0
            ndd2_seen = 0
            vol_seen = 0
            it = iter(pref)
            while True:
                batch = next(it, None)
                stop_now = (time.perf_counter() >= deadline) or (bool(target) and positions_seen >= target)
                if WORLD_SIZE > 1:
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
                fu, ft, ob, yb, wb = batch
                yb = yb.float()
                wb = wb.float() * 0.5
                n_main = fu.size(0)
                sw = torch.zeros(n_main, dtype=torch.float32)
                hs = torch.zeros(n_main, dtype=torch.float32)
                if use_cuda:
                    sw = sw.pin_memory()
                    hs = hs.pin_memory()
                split_at = 0
                if ndd2 is not None and vol_batch > 0:
                    vfu, vft, vob, vcp, vwdl, vsw, vhs = sample_ndd2_batch(*ndd2[:6], vol_batch, use_cuda)
                    fu = torch.cat([fu, vfu], dim=0)
                    ft = torch.cat([ft, vft], dim=0)
                    ob = torch.cat([ob, vob], dim=0)
                    yb = torch.cat([yb, vcp], dim=0)
                    wb = torch.cat([wb, vwdl], dim=0)
                    sw = torch.cat([sw, vsw], dim=0)
                    hs = torch.cat([hs, vhs], dim=0)
                    split_at = n_main
                _ev, main_v, ndd2_v, vol_v, bs = train_step(fu, ft, ob, yb, wb, sw, hs, split_at)
                step += 1
                global_bs = bs * WORLD_SIZE
                positions_seen += global_bs
                super_seen += global_bs
                seen += bs
                if split_at > 0:
                    mix_n = bs - split_at
                    main_acc += main_v.to(torch.float64) * split_at
                    ndd2_acc += ndd2_v.to(torch.float64) * mix_n
                    main_seen += split_at
                    ndd2_seen += mix_n
                else:
                    main_acc += main_v.to(torch.float64) * bs
                    main_seen += bs
                if float(vol_v.item()) > 0.0 or (split_at > 0):
                    vol_acc += vol_v.to(torch.float64)
                    vol_seen += 1
                if super_seen >= args.superbatch_size:
                    dt = max(1e-6, time.perf_counter() - t0)
                    raw, kept = feeder.stats(ptr)
                    if is_main:
                        print(
                            f"superbatch | pos {positions_seen:,} | "
                            f"main_ev {float(main_acc.item()) / max(1, main_seen):.6f} | "
                            f"ndd2_ev {float(ndd2_acc.item()) / max(1, ndd2_seen):.6f} | "
                            f"vol_loss {float(vol_acc.item()) / max(1, vol_seen):.6f} | "
                            f"lr {current_lr(step, total_steps):.2e} | "
                            f"{(seen * WORLD_SIZE) / dt:,.0f} pos/s | "
                            f"feeder raw={raw:,} kept={kept:,}"
                        )
                    save_checkpoint(step, positions_seen)
                    export_weights()
                    super_seen = 0
                    t0 = time.perf_counter()
                    main_acc.zero_()
                    ndd2_acc.zero_()
                    vol_acc.zero_()
                    seen = 0
                    main_seen = 0
                    ndd2_seen = 0
                    vol_seen = 0
            return True
        finally:
            pref.close()
            feeder.destroy(ptr)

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
                    print(f"download pass={pass_idx} shard={shard_idx} {url} -> {dest}")
                    download_shard(url, dest)
                if WORLD_SIZE > 1:
                    dist.barrier()
                ok = run_paths([dest])
                if WORLD_SIZE > 1:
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
        print_v5_parity(args.out)
    if WORLD_SIZE > 1 and dist.is_initialized():
        dist.destroy_process_group()


def main() -> None:
    ap = argparse.ArgumentParser(description="Train C0NNUE05 (Dual Eval + Volatility + PSQT Bypass)")
    ap.add_argument("--data", default="", help="Comma/glob NDD2 (.bin) or NDD1 (.bin) files")
    ap.add_argument("--features", choices=("ps", "halfk8", "halfk16", "halfk32"), default="halfk32")
    ap.add_argument("--h1", type=int, default=416)
    ap.add_argument("--buckets", type=int, default=8)
    ap.add_argument("--no-psqt", action="store_true")
    ap.add_argument("--no-vol", action="store_true")
    ap.add_argument("--init-from-v4-bin", default="", help="Warm-start from C0NNUE04 .bin")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lr-min", type=float, default=1e-5)
    ap.add_argument("--wdl-lambda", type=float, default=0.70)
    ap.add_argument("--wdl-scale", type=float, default=400.0)
    ap.add_argument("--loss-power", type=float, default=2.6)
    ap.add_argument("--vol-weight", type=float, default=0.04, help="Auxiliary volatility loss weight")
    ap.add_argument("--weight-decay", type=float, default=0.001)
    ap.add_argument("--ema-decay", type=float, default=0.995)
    ap.add_argument("--max-positions", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="c0nnue05.bin")
    ap.add_argument("--parity-check", action="store_true")
    ap.add_argument("--hf-manifest", default="", help='HF URLs or preset "test80-ft" / "test80-9b"')
    ap.add_argument("--binpack", default="", help="comma/glob local .binpack, .binpack.zst, or NDD .bin")
    ap.add_argument("--feeder-lib", default="", help="path to libchess0_feeder.so")
    ap.add_argument("--scratch-dir", default="/kaggle/tmp/hf_shards")
    ap.add_argument("--total-positions", type=int, default=0)
    ap.add_argument("--superbatch-size", type=int, default=100_000_000)
    ap.add_argument("--max-hours", type=float, default=11.2)
    ap.add_argument("--feeder-threads", type=int, default=4)
    ap.add_argument("--reservoir", type=int, default=1_048_576)
    ap.add_argument("--schedule", choices=("wsd", "cosine"), default="cosine")
    ap.add_argument("--warmup-steps", type=int, default=2000)
    ap.add_argument("--decay-frac", type=float, default=0.20)
    ap.add_argument("--checkpoint", default="")
    ap.add_argument("--resume", default="")
    ap.add_argument("--ndd2-vol", default="", help="NDD2 volatility corpus mixed into streaming batches")
    ap.add_argument("--vol-mix-ratio", type=float, default=0.08, help="Fraction of each streaming batch from --ndd2-vol")
    args = ap.parse_args()

    streaming = bool(args.binpack or args.hf_manifest)
    if streaming:
        train_streaming(args)
        return
    if not args.data:
        raise SystemExit("pass --data, --binpack, or --hf-manifest")
    train_local(args)


if __name__ == "__main__":
    main()
