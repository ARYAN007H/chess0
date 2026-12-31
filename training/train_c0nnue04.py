#!/usr/bin/env python3
"""
Chess0 Phase 3 — High-Throughput C0NNUE04 Trainer (Kaggle 2xT4 & Multi-GPU Ready)

Architecture: C0NNUE04
  - Input:  768 (Piece-Square) OR 6144 (HalfK8: 8 king buckets x horizontal mirror)
  - L1:     Shared-perspective Feature Transformer (IN -> H1, i16 quantized at QA=255)
            Only 2 accumulators per ply (us / them) instead of 4.
  - Act:    SCReLU: clamp(acc, 0, 1)^2
  - Output: B material output buckets (default 8, bucket = clamp((pcs - 2) // 4, 0, B-1))
            w2 shape (B, 2*H1) quantized at QB=64, clamped |w2| <= 127/64 so
            clamp(acc_q, 0, 255) * w2_q fits strictly in i16 for 1-cycle SIMD dot products.

Performance innovations over legacy training/nnue_train.py:
  1. Fused nn.EmbeddingBag(IN + 1, H1, mode="sum", padding_idx=IN): zero (B, 32, H1)
     intermediate tensor allocations (15-30x faster L1 forward/backward on CUDA).
  2. Multi-GPU DataParallel + FP16 Tensor Core AMP (torch.amp.autocast) for Kaggle 2xT4.
  3. Threaded pinned-memory async batch prefetcher overlapping CPU gathers & H2D copy.
  4. WDL-blended loss: lambda * sigmoid(cp / K) + (1 - lambda) * game_result_wdl.
  5. Quantization-aware post-step weight clamping (zero post-hoc clipping shock).
  6. Supports NDD1 (.bin from Rust `chess0-cli datagen`), Lichess .parquet, and
     --predecoded chunk dirs (fa.raw / fb.raw / m.raw / l.raw).
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import queue
import struct
import threading
import time
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

MAGIC_V4 = b"C0NNUE04"
QA = 255
QB = 64
SCALE = 400
# Hard clamp bounds so quantized weights never overflow i16 during SIMD dot_screlu_v4:
# max |acc_q * w2_q| = 255 * 127 = 32,385 <= 32,767 (i16::MAX)
W1_CLIP = 7.5
B1_CLIP = 7.5
W2_CLIP = 127.0 / QB  # 1.984375

PIECE_CHAR_MAP = {
    "P": 0, "N": 1, "B": 2, "R": 3, "Q": 4, "K": 5,
    "p": 6, "n": 7, "b": 8, "r": 9, "q": 10, "k": 11,
}

PARITY_FENS = [
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
    "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
]


# ---------------------------------------------------------------------------
# Feature Extraction (Bit-exact with rust/chess0-rs/src/nnue.rs)
# ---------------------------------------------------------------------------

def fen_to_codes(fen: str) -> Tuple[Optional[np.ndarray], int]:
    parts = fen.split()
    if len(parts) < 2:
        return None, 0
    codes = np.full(64, 15, dtype=np.uint8)
    rank, file = 7, 0
    for ch in parts[0]:
        if ch == "/":
            rank -= 1
            file = 0
        elif "1" <= ch <= "8":
            file += ord(ch) - ord("0")
        else:
            code = PIECE_CHAR_MAP.get(ch)
            if code is None or rank < 0 or file > 7:
                return None, 0
            codes[rank * 8 + file] = code
            file += 1
    stm = 1 if parts[1] == "b" else 0
    return codes, stm


def codes_batch_to_features(
    codes: np.ndarray,
    stm: np.ndarray,
    features: str,
    buckets: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Vectorized NDD1/FEN batch decoder -> (feat_us[N,32], feat_them[N,32], out_bucket[N]).
    Unused slots are padded with PAD_IDX = IN (768 or 6144).
    """
    n = codes.shape[0]
    inp = 6144 if features == "halfk8" else 768
    sq = np.arange(64, dtype=np.int32)[None, :]  # (1, 64)
    valid = codes < 12
    is_white = codes < 6
    pc = (codes % 6).astype(np.int32)

    # White perspective (persp_white = True) & Black perspective (persp_white = False)
    if features == "ps":
        f_white = np.where(is_white, pc, pc + 6) * 64 + sq
        f_black = np.where(~is_white, pc, pc + 6) * 64 + (sq ^ 56)
    else:
        # Locate White king (code == 5) and Black king (code == 11)
        wk = np.argmax(codes == 5, axis=1).astype(np.int32)   # (N,)
        bk = np.argmax(codes == 11, axis=1).astype(np.int32)  # (N,)

        wk_ori = wk
        w_mir = (wk_ori & 7) >= 4
        wk_m = np.where(w_mir, wk_ori ^ 7, wk_ori)
        w_bkt = np.where((wk_m >> 3) >= 4, 4, 0) + (wk_m & 7)
        sq_w = np.where(w_mir[:, None], sq ^ 7, sq)
        f_white = w_bkt[:, None] * 768 + np.where(is_white, pc, pc + 6) * 64 + sq_w

        bk_ori = bk ^ 56
        b_mir = (bk_ori & 7) >= 4
        bk_m = np.where(b_mir, bk_ori ^ 7, bk_ori)
        b_bkt = np.where((bk_m >> 3) >= 4, 4, 0) + (bk_m & 7)
        sq_b = sq ^ 56
        sq_b = np.where(b_mir[:, None], sq_b ^ 7, sq_b)
        f_black = b_bkt[:, None] * 768 + np.where(~is_white, pc, pc + 6) * 64 + sq_b

    # STM-oriented perspectives: us = f_white if stm==0 else f_black
    stm_b = (stm == 1)[:, None]
    f_us_all = np.where(stm_b, f_black, f_white)
    f_th_all = np.where(stm_b, f_white, f_black)

    # Pack active indices into fixed (N, 32) arrays padded with PAD_IDX = inp
    # Fast vectorized pack via argsort on (~valid)
    order = np.argsort(~valid, axis=1, kind="stable")[:, :32]
    rows = np.arange(n)[:, None]
    v32 = valid[rows, order]
    feat_us = np.where(v32, f_us_all[rows, order], inp).astype(np.uint16)
    feat_them = np.where(v32, f_th_all[rows, order], inp).astype(np.uint16)

    pcs = valid.sum(axis=1).astype(np.int32)
    out_bucket = np.clip((np.maximum(pcs - 2, 0)) // 4, 0, buckets - 1).astype(np.uint8)
    return feat_us, feat_them, out_bucket


# ---------------------------------------------------------------------------
# Dataset Loaders (NDD1 .bin, Lichess .parquet, --predecoded chunks)
# ---------------------------------------------------------------------------

def load_ndd1(paths: List[str], features: str, buckets: int, max_positions: int = 0):
    """Loads one or more 36-byte-record NDD1 binary files (glob supported)."""
    counts = []
    for p in paths:
        with open(p, "rb") as f:
            hdr = f.read(8)
        if len(hdr) < 8 or hdr[:4] != b"NDD1":
            raise ValueError(f"{p}: not a valid NDD1 file")
        counts.append(struct.unpack("<I", hdr[4:8])[0])

    total = sum(counts)
    if max_positions > 0:
        total = min(total, max_positions)
    if total == 0:
        raise SystemExit("NDD1 dataset has 0 positions")

    feat_us = np.empty((total, 32), dtype=np.uint16)
    feat_them = np.empty((total, 32), dtype=np.uint16)
    out_bkt = np.empty(total, dtype=np.uint8)
    cp = np.empty(total, dtype=np.float32)
    wdl = np.empty(total, dtype=np.float32)

    CH = 100_000
    pos = 0
    for path, cnt in zip(paths, counts):
        if pos >= total:
            break
        raw = np.fromfile(path, dtype=np.uint8)
        take = min(cnt, total - pos)
        for s in range(0, take, CH):
            e = min(s + CH, take)
            m = e - s
            recs = raw[8 + s * 36 : 8 + e * 36].reshape(m, 36)
            stm = recs[:, 0]
            codes = np.empty((m, 64), dtype=np.uint8)
            codes[:, 0::2] = recs[:, 1:33] & 0x0F
            codes[:, 1::2] = recs[:, 1:33] >> 4

            fu, ft, ob = codes_batch_to_features(codes, stm, features, buckets)
            feat_us[pos : pos + m] = fu
            feat_them[pos : pos + m] = ft
            out_bkt[pos : pos + m] = ob
            cp[pos : pos + m] = recs[:, 33:35].copy().view("<i2").reshape(m).astype(np.float32)
            # NDD1 result byte: 0=loss, 1=draw, 2=win -> float WDL in {0.0, 0.5, 1.0}
            wdl[pos : pos + m] = recs[:, 35].astype(np.float32) * 0.5
            pos += m

    print(f"loaded NDD1: {pos:,} positions from {len(paths)} file(s)")
    return feat_us[:pos], feat_them[:pos], out_bkt[:pos], cp[:pos], wdl[:pos], True


def load_parquet(pattern: str, features: str, buckets: int, min_depth: int, max_positions: int):
    """Loads Lichess evaluation Parquet files (white-POV cp -> STM-POV)."""
    import pyarrow.parquet as pq

    files = sorted(glob.glob(pattern, recursive=True))
    if not files:
        raise ValueError(f"no parquet files match {pattern}")

    us_chunks, th_chunks, bkt_chunks, cp_chunks = [], [], [], []
    kept = 0
    for fpath in files:
        pf = pq.ParquetFile(fpath)
        for batch in pf.iter_batches(batch_size=131072):
            cols = batch.to_pydict()
            fens = cols.get("fen") or cols.get("FEN")
            cps = cols.get("cp") if "cp" in cols else cols.get("eval")
            depths = cols.get("depth")
            if fens is None or cps is None:
                continue

            codes_list, stm_list, cp_list = [], [], []
            for idx in range(len(fens)):
                if depths is not None and (depths[idx] is None or depths[idx] < min_depth):
                    continue
                ev = cps[idx]
                if ev is None or not math.isfinite(float(ev)):
                    continue
                c, s = fen_to_codes(fens[idx])
                if c is None:
                    continue
                ev_stm = float(ev) if s == 0 else -float(ev)
                ev_stm = max(-3200.0, min(3200.0, ev_stm))
                codes_list.append(c)
                stm_list.append(s)
                cp_list.append(ev_stm)
                if max_positions and kept + len(cp_list) >= max_positions:
                    break

            if not cp_list:
                continue
            codes_arr = np.stack(codes_list)
            stm_arr = np.array(stm_list, dtype=np.uint8)
            fu, ft, ob = codes_batch_to_features(codes_arr, stm_arr, features, buckets)
            us_chunks.append(fu)
            th_chunks.append(ft)
            bkt_chunks.append(ob)
            cp_chunks.append(np.array(cp_list, dtype=np.float32))
            kept += len(cp_list)
            if max_positions and kept >= max_positions:
                break
        if max_positions and kept >= max_positions:
            break

    if kept == 0:
        raise SystemExit("parquet: 0 usable positions")
    print(f"loaded parquet: {kept:,} positions from {len(files)} file(s)")
    return (
        np.concatenate(us_chunks),
        np.concatenate(th_chunks),
        np.concatenate(bkt_chunks),
        np.concatenate(cp_chunks),
        None,
        False,
    )


def load_predecoded_dirs(dirs: List[str], features: str, buckets: int, max_positions: int = 0):
    """
    Loads existing --decode-only memmap dirs (fa.raw, fb.raw, m.raw, l.raw)
    produced by training/nnue_train.py without re-decoding Parquet!
    """
    inp = 6144 if features == "halfk8" else 768
    us_parts, th_parts, bkt_parts, cp_parts = [], [], [], []
    total = 0

    for d in dirs:
        with open(os.path.join(d, "manifest.json")) as f:
            meta = json.load(f)
        if meta.get("input", 768) != inp:
            raise SystemExit(
                f"predecoded dir {d} has input={meta.get('input')} != expected {inp} for --features {features}"
            )
        n = int(meta["positions"])
        if max_positions > 0:
            n = min(n, max(0, max_positions - total))
        if n <= 0:
            break

        fa = np.memmap(os.path.join(d, "fa.raw"), np.int16, mode="r", shape=(meta["positions"], 32))[:n]
        fb = np.memmap(os.path.join(d, "fb.raw"), np.int16, mode="r", shape=(meta["positions"], 32))[:n]
        mk = np.memmap(os.path.join(d, "m.raw"), np.uint8, mode="r", shape=(meta["positions"], 32))[:n]
        lb = np.memmap(os.path.join(d, "l.raw"), np.float32, mode="r", shape=(meta["positions"],))[:n]

        # Convert masked slots to PAD_IDX = inp
        fu = np.where(mk != 0, fa, inp).astype(np.uint16)
        ft = np.where(mk != 0, fb, inp).astype(np.uint16)
        pcs = mk.sum(axis=1).astype(np.int32)
        ob = np.clip((np.maximum(pcs - 2, 0)) // 4, 0, buckets - 1).astype(np.uint8)
        us_parts.append(fu)
        th_parts.append(ft)
        bkt_parts.append(ob)
        cp_parts.append(np.array(lb, dtype=np.float32))
        total += n

    print(f"loaded predecoded: {total:,} positions from {len(dirs)} dir(s)")
    return (
        np.concatenate(us_parts),
        np.concatenate(th_parts),
        np.concatenate(bkt_parts),
        np.concatenate(cp_parts),
        None,
        False,
    )


# ---------------------------------------------------------------------------
# Model: C0NNUE04 (Shared Perspective + Fused EmbeddingBag + Output Buckets)
# ---------------------------------------------------------------------------

class C0NNUE04(nn.Module):
    def __init__(self, inp: int, h1: int, buckets: int = 8):
        super().__init__()
        self.inp = inp
        self.h1 = h1
        self.buckets = buckets
        # Row `inp` is permanent zero padding for unused piece slots
        self.emb = nn.EmbeddingBag(inp + 1, h1, mode="sum", padding_idx=inp)
        self.b1 = nn.Parameter(torch.zeros(h1))
        self.w2 = nn.Parameter(torch.zeros(buckets, 2 * h1))
        self.b2 = nn.Parameter(torch.zeros(buckets))

        with torch.no_grad():
            nn.init.normal_(self.emb.weight, std=1.0 / math.sqrt(inp))
            self.emb.weight[inp].zero_()
            nn.init.zeros_(self.b1)
            nn.init.normal_(self.w2, std=1.0 / math.sqrt(2 * h1))
            nn.init.zeros_(self.b2)

    @torch.no_grad()
    def clamp_weights_(self):
        self.emb.weight.clamp_(-W1_CLIP, W1_CLIP)
        self.emb.weight[self.inp].zero_()
        self.b1.clamp_(-B1_CLIP, B1_CLIP)
        self.w2.clamp_(-W2_CLIP, W2_CLIP)

    def forward(self, idx_us: torch.Tensor, idx_them: torch.Tensor, bucket: torch.Tensor) -> torch.Tensor:
        acc_us = self.emb(idx_us) + self.b1
        acc_them = self.emb(idx_them) + self.b1

        act_us = acc_us.clamp(0.0, 1.0)
        act_us = act_us * act_us
        act_them = acc_them.clamp(0.0, 1.0)
        act_them = act_them * act_them

        h = torch.cat([act_us, act_them], dim=1)  # (B, 2*H1)
        w = self.w2[bucket]                       # (B, 2*H1)
        b = self.b2[bucket]                       # (B,)
        return (h * w).sum(dim=1) + b


# ---------------------------------------------------------------------------
# Pinned-Memory Async Batch Prefetcher (keeps Kaggle 2xT4 saturated)
# ---------------------------------------------------------------------------

class AsyncBatchIter:
    def __init__(
        self,
        feat_us: np.ndarray,
        feat_them: np.ndarray,
        out_bkt: np.ndarray,
        cp: np.ndarray,
        wdl: Optional[np.ndarray],
        indices: np.ndarray,
        batch_size: int,
        pin_memory: bool,
        shuffle: bool,
    ):
        self.feat_us = feat_us
        self.feat_them = feat_them
        self.out_bkt = out_bkt
        self.cp = cp
        self.wdl = wdl
        self.indices = indices
        self.batch_size = batch_size
        self.pin_memory = pin_memory
        self.shuffle = shuffle

    def __iter__(self):
        idx = self.indices.copy()
        if self.shuffle:
            np.random.shuffle(idx)
        n = len(idx)
        n_batches = n // self.batch_size if self.shuffle else (n + self.batch_size - 1) // self.batch_size
        q: queue.Queue = queue.Queue(maxsize=4)
        sentinel = object()

        def producer():
            try:
                for b in range(n_batches):
                    sl = idx[b * self.batch_size : (b + 1) * self.batch_size]
                    fu = torch.from_numpy(self.feat_us[sl].astype(np.int64))
                    ft = torch.from_numpy(self.feat_them[sl].astype(np.int64))
                    ob = torch.from_numpy(self.out_bkt[sl].astype(np.int64))
                    yb = torch.from_numpy(self.cp[sl])
                    wb = torch.from_numpy(self.wdl[sl]) if self.wdl is not None else None
                    if self.pin_memory:
                        fu = fu.pin_memory()
                        ft = ft.pin_memory()
                        ob = ob.pin_memory()
                        yb = yb.pin_memory()
                        if wb is not None:
                            wb = wb.pin_memory()
                    q.put((fu, ft, ob, yb, wb))
            finally:
                q.put(sentinel)

        t = threading.Thread(target=producer, daemon=True)
        t.start()
        while True:
            item = q.get()
            if item is sentinel:
                break
            yield item
        t.join()


# ---------------------------------------------------------------------------
# Quantization, Atomic Export & Bit-Exact Integer Reference Forward
# ---------------------------------------------------------------------------

def quantize_and_save_v4(model: C0NNUE04, out_path: str) -> None:
    model.clamp_weights_()
    w1 = model.emb.weight[: model.inp].detach().cpu().float().numpy()
    b1 = model.b1.detach().cpu().float().numpy()
    w2 = model.w2.detach().cpu().float().numpy()
    b2 = model.b2.detach().cpu().float().numpy()

    for name, arr in (("w1", w1), ("b1", b1), ("w2", w2), ("b2", b2)):
        if not np.isfinite(arr).all():
            raise SystemExit(f"quantize: {name} contains NaN/Inf; aborting")

    w1q = np.clip(np.round(w1 * QA), -32767, 32767).astype("<i2")
    b1q = np.clip(np.round(b1 * QA), -32767, 32767).astype("<i2")
    # Strict [-127, 127] clamp guarantees 255 * 127 = 32,385 <= i16::MAX in SIMD dot!
    w2q = np.clip(np.round(w2 * QB), -127, 127).astype("<i2")
    b2q = np.round(b2 * (QA * QB)).astype("<i4")

    blob = bytearray()
    blob += MAGIC_V4
    blob += struct.pack("<IIIhhh", model.inp, model.h1, model.buckets, QA, QB, SCALE)
    blob += w1q.tobytes()
    blob += b1q.tobytes()
    blob += w2q.tobytes()
    blob += b2q.tobytes()

    d = os.path.dirname(out_path)
    if d:
        os.makedirs(d, exist_ok=True)
    tmp = out_path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(blob)
    os.replace(tmp, out_path)
    print(
        f"saved C0NNUE04 -> {out_path} ({len(blob) / 1024:.1f} KB, "
        f"in={model.inp} h1={model.h1} buckets={model.buckets} QA={QA} QB={QB} SCALE={SCALE})"
    )


def load_v4_bin(path: str):
    raw = open(path, "rb").read()
    assert raw[:8] == MAGIC_V4, f"bad magic {raw[:8]!r}"
    inp, h1, buckets, qa, qb, scale = struct.unpack("<IIIhhh", raw[8:26])
    off = 26
    w1_len = inp * h1
    w1 = np.frombuffer(raw, "<i2", w1_len, off).reshape(inp, h1)
    off += w1_len * 2
    b1 = np.frombuffer(raw, "<i2", h1, off)
    off += h1 * 2
    w2_len = buckets * 2 * h1
    w2 = np.frombuffer(raw, "<i2", w2_len, off).reshape(buckets, 2 * h1)
    off += w2_len * 2
    b2 = np.frombuffer(raw, "<i4", buckets, off)
    off += buckets * 4
    assert off == len(raw), f"trailing bytes: {off} != {len(raw)}"
    return inp, h1, buckets, qa, qb, scale, w1, b1, w2, b2


def eval_v4_int_white_pov(bin_path: str, fen: str) -> int:
    """Bit-exact Python mirror of rust/chess0-rs/src/nnue.rs eval_v4_bucket."""
    inp, h1, buckets, qa, qb, scale, w1, b1, w2, b2 = load_v4_bin(bin_path)
    features = "halfk8" if inp == 6144 else "ps"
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

    w_us = w2[bkt, :h1].astype(np.int64)
    w_th = w2[bkt, h1:].astype(np.int64)
    total = int((c_us * w_us * c_us).sum() + (c_th * w_th * c_th).sum() + int(b2[bkt]) * qa)

    num = total * scale
    den = qa * qa * qb
    two_den = den * 2
    adj = num * 2 + den
    if adj >= 0:
        cp_stm = adj // two_den
    else:
        cp_stm = -((-adj + two_den - 1) // two_den)
    return cp_stm if stm == 0 else -cp_stm


def print_parity_table(bin_path: str) -> None:
    for fen in PARITY_FENS:
        cp = eval_v4_int_white_pov(bin_path, fen)
        print(f"PY_PARITY {cp} | {fen}")


# ---------------------------------------------------------------------------
# Main Training Loop
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="Train C0NNUE04 (Kaggle 2xT4 optimized)")
    ap.add_argument("--data", default="", help="NDD1 .bin (comma/glob) or .parquet glob")
    ap.add_argument("--predecoded", default="", help="comma-separated --decode-only chunk dirs")
    ap.add_argument("--features", choices=("ps", "halfk8"), default="halfk8")
    ap.add_argument("--h1", type=int, default=256, help="L1 width (multiple of 16, <= 512)")
    ap.add_argument("--buckets", type=int, default=8, help="Material output buckets (1..8)")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=16384)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lr-min", type=float, default=1e-5)
    ap.add_argument("--wdl-lambda", type=float, default=0.75, help="Weight on eval vs WDL (1.0=eval only, 0.75=75% eval + 25% WDL)")
    ap.add_argument("--wdl-scale", type=float, default=400.0, help="Sigmoid cp divisor K")
    ap.add_argument("--min-depth", type=int, default=15)
    ap.add_argument("--max-positions", type=int, default=0)
    ap.add_argument("--val-frac", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume", default="", help="Resume float .pt checkpoint")
    ap.add_argument("--checkpoint", default="c0nnue04_float.pt")
    ap.add_argument("--out", default="c0nnue04.bin")
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--parity-check", action="store_true", help="Print bit-exact integer parity evals after export")
    args = ap.parse_args()

    if args.h1 <= 0 or args.h1 > 512 or (args.h1 % 16) != 0:
        raise SystemExit("--h1 must be a multiple of 16 in [16, 512]")
    if not (1 <= args.buckets <= 8):
        raise SystemExit("--buckets must be in [1, 8]")

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    inp = 6144 if args.features == "halfk8" else 768
    if args.predecoded:
        dirs = [d.strip() for d in args.predecoded.split(",") if d.strip()]
        feat_us, feat_them, out_bkt, cp, wdl, has_wdl = load_predecoded_dirs(
            dirs, args.features, args.buckets, args.max_positions
        )
    elif args.data:
        parts = [p.strip() for p in args.data.split(",") if p.strip()]
        expanded: List[str] = []
        for p in parts:
            m = sorted(glob.glob(p, recursive=True))
            expanded.extend(m if m else [p])
        if expanded[0].endswith(".parquet"):
            feat_us, feat_them, out_bkt, cp, wdl, has_wdl = load_parquet(
                args.data, args.features, args.buckets, args.min_depth, args.max_positions
            )
        else:
            feat_us, feat_them, out_bkt, cp, wdl, has_wdl = load_ndd1(
                expanded, args.features, args.buckets, args.max_positions
            )
    else:
        raise SystemExit("pass --data or --predecoded")

    n = len(cp)
    perm = np.random.permutation(n)
    n_val = max(1, min(200_000, int(n * args.val_frac))) if n >= 20 else 0
    val_idx = perm[:n_val]
    trn_idx = perm[n_val:] if n_val > 0 else perm

    use_cuda = torch.cuda.is_available()
    n_gpus = torch.cuda.device_count() if use_cuda else 0
    dev = torch.device("cuda:0" if use_cuda else "cpu")
    use_amp = use_cuda and not args.no_amp

    base_model = C0NNUE04(inp=inp, h1=args.h1, buckets=args.buckets).to(dev)
    if args.resume:
        base_model.load_state_dict(torch.load(args.resume, map_location=dev))
        print(f"resumed checkpoint: {args.resume}")

    model: nn.Module = nn.DataParallel(base_model) if n_gpus > 1 else base_model
    print(
        f"C0NNUE04 training: ({inp} -> {args.h1})x2 -> {args.buckets} buckets | "
        f"device={dev} (gpus={n_gpus}, amp={use_amp}) | "
        f"train={len(trn_idx):,} val={len(val_idx):,} batch={args.batch} "
        f"wdl_blend={args.wdl_lambda if has_wdl else 1.0:.2f}"
    )

    opt = torch.optim.AdamW(base_model.parameters(), lr=args.lr, betas=(0.9, 0.999), weight_decay=0.0)
    steps_per_epoch = max(1, len(trn_idx) // args.batch)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(1, args.epochs * steps_per_epoch), eta_min=args.lr_min
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    def compute_loss(pred: torch.Tensor, yb: torch.Tensor, wb: Optional[torch.Tensor]) -> torch.Tensor:
        p_wdl = torch.sigmoid(pred * (SCALE / args.wdl_scale))
        t_eval = torch.sigmoid(yb / args.wdl_scale)
        if wb is not None and args.wdl_lambda < 1.0:
            tgt = args.wdl_lambda * t_eval + (1.0 - args.wdl_lambda) * wb
        else:
            tgt = t_eval
        return F.mse_loss(p_wdl, tgt)

    @torch.no_grad()
    def eval_val() -> float:
        if len(val_idx) == 0:
            return 0.0
        model.eval()
        tot_loss = 0.0
        tot_n = 0
        for fu, ft, ob, yb, wb in AsyncBatchIter(
            feat_us, feat_them, out_bkt, cp, wdl, val_idx, args.batch, use_cuda, shuffle=False
        ):
            fu = fu.to(dev, non_blocking=True)
            ft = ft.to(dev, non_blocking=True)
            ob = ob.to(dev, non_blocking=True)
            yb = yb.to(dev, non_blocking=True)
            wb_d = wb.to(dev, non_blocking=True) if wb is not None else None
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                pred = model(fu, ft, ob)
                loss = compute_loss(pred, yb, wb_d)
            bs = fu.size(0)
            tot_loss += loss.item() * bs
            tot_n += bs
        model.train()
        return tot_loss / max(1, tot_n)

    best_val = float("inf")
    best_state = None

    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        loss_sum = 0.0
        seen = 0

        for fu, ft, ob, yb, wb in AsyncBatchIter(
            feat_us, feat_them, out_bkt, cp, wdl, trn_idx, args.batch, use_cuda, shuffle=True
        ):
            fu = fu.to(dev, non_blocking=True)
            ft = ft.to(dev, non_blocking=True)
            ob = ob.to(dev, non_blocking=True)
            yb = yb.to(dev, non_blocking=True)
            wb_d = wb.to(dev, non_blocking=True) if wb is not None else None

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                pred = model(fu, ft, ob)
                loss = compute_loss(pred, yb, wb_d)

            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            base_model.clamp_weights_()
            sched.step()

            bs = fu.size(0)
            loss_sum += loss.item() * bs
            seen += bs

        dt = max(1e-6, time.perf_counter() - t0)
        val_l = eval_val()
        if val_l <= best_val:
            best_val = val_l
            best_state = {k: v.detach().cpu().clone() for k, v in base_model.state_dict().items()}
            if args.checkpoint:
                d = os.path.dirname(args.checkpoint)
                if d:
                    os.makedirs(d, exist_ok=True)
                tmp = args.checkpoint + ".tmp"
                torch.save(best_state, tmp)
                os.replace(tmp, args.checkpoint)

        lr_now = sched.get_last_lr()[0]
        print(
            f"epoch {epoch:02d}/{args.epochs} | train {loss_sum / max(1, seen):.6f} | "
            f"val {val_l:.6f} | lr {lr_now:.2e} | {seen / dt:,.0f} pos/s ({dt:.2f}s)"
        )

    if best_state is not None:
        base_model.load_state_dict(best_state)
    quantize_and_save_v4(base_model, args.out)
    if args.parity_check:
        print_parity_table(args.out)


if __name__ == "__main__":
    main()
