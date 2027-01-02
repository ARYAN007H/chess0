#!/usr/bin/env python3
"""
Chess0 Phase 3 — High-Throughput C0NNUE04 Trainer (Kaggle 2xT4 & Multi-GPU Ready)

Architecture: C0NNUE04
  - Input:  768 (Piece-Square) OR 6144/12288/24576 (HalfK8/16/32)
  - L1:     Shared-perspective Feature Transformer (IN -> H1, i16 quantized at QA=255)
            Only 2 accumulators per ply (us / them) instead of 4.
  - Act:    SCReLU: clamp(acc, 0, 1)^2
  - Output: B material output buckets (default 8, bucket = clamp((pcs - 2) // 4, 0, B-1))
            w2 shape (B, 2*H1) quantized at QB=64, clamped |w2| <= 127/64 so
            clamp(acc_q, 0, 255) * w2_q fits strictly in i16 for 1-cycle SIMD dot products.

Performance innovations over legacy training/nnue_train.py:
  1. Fused nn.EmbeddingBag(IN + 1, H1, mode="sum", padding_idx=IN): zero (B, 32, H1)
     intermediate tensor allocations (15-30x faster L1 forward/backward on CUDA).
  2. Multi-GPU DataParallel / DistributedDataParallel + FP16 Tensor Core AMP for Kaggle 2xT4.
  3. Threaded pinned-memory async batch prefetcher overlapping CPU gathers & H2D copy.
  4. WDL-blended loss: lambda * sigmoid(cp / K) + (1 - lambda) * game_result_wdl.
  5. Quantization-aware post-step weight clamping (zero post-hoc clipping shock).
  6. Supports NDD1 (.bin from Rust `chess0-cli datagen`), Lichess .parquet, and
     --predecoded chunk dirs (fa.raw / fb.raw / m.raw / l.raw).
  7. Optional Rust libchess0_feeder.so streaming of .binpack / .binpack.zst / NDD1
     and Hugging Face 9B shard download.
"""

from __future__ import annotations

import argparse
import ctypes
import glob
import json
import math
import os
import queue
import struct
import subprocess
import threading
import time
import datetime
from typing import List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

MAGIC_V4 = b"C0NNUE04"
QA = 255
QB = 64
SCALE = 400
# Hard clamp bounds so quantized weights never overflow i16 during SIMD dot_screlu_v4:
# max |acc_q * w2_q| = 255 * 127 = 32,385 <= 32,767 (i16::MAX)
# 32 pieces * 3.9 * QA(255) + 1.0 * QA(255) = 32,079 < 32,767, so the i16 accumulator cannot wrap.
W1_CLIP = 3.9
B1_CLIP = 1.0
W2_CLIP = 127.0 / QB  # 1.984375

FEATURE_INP = {
    "ps": 768,
    "halfk8": 6144,
    "halfk16": 12288,
    "halfk32": 24576,
}
INP_FEATURES = {v: k for k, v in FEATURE_INP.items()}

HF_TEST80_9B = [
    "https://huggingface.co/datasets/linrock/test80-2024/resolve/main/test80-2024-01-jan-2tb7p.min-v2.v6.binpack.zst",
    "https://huggingface.co/datasets/linrock/test80-2024/resolve/main/test80-2024-02-feb-2tb7p.min-v2.v6.binpack.zst",
    "https://huggingface.co/datasets/linrock/test80-2024/resolve/main/test80-2024-03-mar-2tb7p.min-v2.v6.binpack.zst",
    "https://huggingface.co/datasets/linrock/test80-2024/resolve/main/test80-2024-04-apr-2tb7p.min-v2.v6.binpack.zst",
    "https://huggingface.co/datasets/linrock/test80-2024/resolve/main/test80-2024-05-may-2tb7p.min-v2.v6.binpack.zst",
    "https://huggingface.co/datasets/linrock/test80-2024/resolve/main/test80-2024-06-jun-2tb7p.min-v2.v6.binpack.zst",
    "https://huggingface.co/datasets/official-stockfish/master-binpacks/resolve/main/fishpack32.binpack",
]

HF_TEST80_FT = [
    "https://huggingface.co/datasets/linrock/test80-2024/resolve/main/test80-2024-06-jun-2tb7p.min-v2.v6.binpack.zst",
    "https://huggingface.co/datasets/official-stockfish/master-binpacks/resolve/main/fishpack32.binpack",
    "https://huggingface.co/datasets/linrock/test80-2024/resolve/main/test80-2024-05-may-2tb7p.min-v2.v6.binpack.zst",
    "https://huggingface.co/datasets/linrock/test80-2024/resolve/main/test80-2024-04-apr-2tb7p.min-v2.v6.binpack.zst",
    "https://huggingface.co/datasets/linrock/test80-2024/resolve/main/test80-2024-03-mar-2tb7p.min-v2.v6.binpack.zst",
    "https://huggingface.co/datasets/linrock/test80-2024/resolve/main/test80-2024-02-feb-2tb7p.min-v2.v6.binpack.zst",
    "https://huggingface.co/datasets/linrock/test80-2024/resolve/main/test80-2024-01-jan-2tb7p.min-v2.v6.binpack.zst",
]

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


def halfk_bucket_mirror(king_sq: np.ndarray, persp_white: bool, king_buckets: int):
    """Vectorized mirror of rust/chess0-rs/src/nnue.rs halfk_bucket_mirror."""
    if king_buckets <= 1:
        zeros = np.zeros_like(king_sq)
        return zeros, np.zeros(king_sq.shape[0], dtype=bool)
    king = king_sq if persp_white else (king_sq ^ 56)
    mirror = (king & 7) >= 4
    king_m = np.where(mirror, king ^ 7, king)
    file = king_m & 7
    rank = king_m >> 3
    if king_buckets == 32:
        bucket = rank * 4 + file
    elif king_buckets == 16:
        bucket = (rank >> 1) * 4 + file
    else:
        bucket = np.where(rank >= 4, 4, 0) + file
    return bucket.astype(np.int32), mirror


def codes_batch_to_features(
    codes: np.ndarray,
    stm: np.ndarray,
    features: str,
    buckets: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Vectorized NDD1/FEN batch decoder -> (feat_us[N,32], feat_them[N,32], out_bucket[N]).
    Unused slots are padded with PAD_IDX = IN.
    """
    n = codes.shape[0]
    inp = FEATURE_INP[features]
    king_buckets = inp // 768
    sq = np.arange(64, dtype=np.int32)[None, :]  # (1, 64)
    valid = codes < 12
    is_white = codes < 6
    pc = (codes % 6).astype(np.int32)

    if features == "ps":
        f_white = np.where(is_white, pc, pc + 6) * 64 + sq
        f_black = np.where(~is_white, pc, pc + 6) * 64 + (sq ^ 56)
    else:
        wk = np.argmax(codes == 5, axis=1).astype(np.int32)
        bk = np.argmax(codes == 11, axis=1).astype(np.int32)

        w_bkt, w_mir = halfk_bucket_mirror(wk, True, king_buckets)
        sq_w = np.where(w_mir[:, None], sq ^ 7, sq)
        f_white = w_bkt[:, None] * 768 + np.where(is_white, pc, pc + 6) * 64 + sq_w

        b_bkt, b_mir = halfk_bucket_mirror(bk, False, king_buckets)
        sq_b = sq ^ 56
        sq_b = np.where(b_mir[:, None], sq_b ^ 7, sq_b)
        f_black = b_bkt[:, None] * 768 + np.where(~is_white, pc, pc + 6) * 64 + sq_b

    stm_b = (stm == 1)[:, None]
    f_us_all = np.where(stm_b, f_black, f_white)
    f_th_all = np.where(stm_b, f_white, f_black)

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


class ChunkedArray:
    """Zero-copy view over a list of per-chunk arrays (no np.concatenate)."""

    def __init__(self, parts: List[np.ndarray]):
        self.parts = parts
        self.sizes = np.array([len(p) for p in parts], dtype=np.int64)
        self.offsets = np.concatenate([[0], np.cumsum(self.sizes)])
        self.n = int(self.offsets[-1])

    def __len__(self) -> int:
        return self.n

    def take(self, idx: np.ndarray) -> np.ndarray:
        idx = np.asarray(idx)
        out = np.empty((len(idx),) + self.parts[0].shape[1:], dtype=self.parts[0].dtype)
        chunk_ids = np.searchsorted(self.offsets, idx, side="right") - 1
        for c in np.unique(chunk_ids):
            mask = chunk_ids == c
            local = idx[mask] - self.offsets[c]
            out[mask] = self.parts[int(c)][local]
        return out


def load_predecoded_dirs(dirs: List[str], features: str, buckets: int, max_positions: int = 0):
    """
    Loads existing --decode-only memmap dirs (fa.raw, fb.raw, m.raw, l.raw)
    produced by training/nnue_train.py without re-decoding Parquet.
    Returns chunked arrays so large corpora never need np.concatenate.
    """
    inp = FEATURE_INP[features]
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
        ChunkedArray(us_parts),
        ChunkedArray(th_parts),
        ChunkedArray(bkt_parts),
        ChunkedArray(cp_parts),
        None,
        False,
    )


ArrayLike = Union[np.ndarray, ChunkedArray]


def take_rows(arr: ArrayLike, idx: np.ndarray) -> np.ndarray:
    if isinstance(arr, ChunkedArray):
        return arr.take(idx)
    return arr[idx]


# ---------------------------------------------------------------------------
# Model: C0NNUE04 (Shared Perspective + Fused EmbeddingBag + Output Buckets)
# ---------------------------------------------------------------------------

def build_factorizer_luts(inp: int) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    king_buckets = inp // 768
    ps = torch.empty(inp + 1, dtype=torch.long)
    ps[:inp] = torch.arange(inp, dtype=torch.long) % 768
    ps[inp] = 768
    hk8 = None
    if king_buckets >= 16:
        hk8 = torch.empty(inp + 1, dtype=torch.long)
        feat = torch.arange(inp, dtype=torch.long)
        bucket = feat // 768
        rem = feat % 768
        file = bucket & 3
        if king_buckets == 32:
            rank = bucket >> 2
            hk8_b = torch.where(rank >= 4, 4, 0) + file
        else:
            rank_pair = bucket >> 2
            hk8_b = torch.where(rank_pair >= 2, 4, 0) + file
        hk8[:inp] = hk8_b * 768 + rem
        hk8[inp] = 6144
    return ps, hk8


class C0NNUE04(nn.Module):
    def __init__(self, inp: int, h1: int, buckets: int = 8, factorizer: bool = False):
        super().__init__()
        self.inp = inp
        self.h1 = h1
        self.buckets = buckets
        self.king_buckets = inp // 768
        self.factorizer = bool(factorizer) and self.king_buckets >= 8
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

        if self.factorizer:
            self.emb_ps = nn.EmbeddingBag(769, h1, mode="sum", padding_idx=768)
            with torch.no_grad():
                nn.init.normal_(self.emb_ps.weight, std=0.5 / math.sqrt(768))
                self.emb_ps.weight[768].zero_()
            ps_lut, hk8_lut = build_factorizer_luts(inp)
            self.register_buffer("ps_lut", ps_lut)
            if self.king_buckets >= 16 and hk8_lut is not None:
                self.emb_hk8 = nn.EmbeddingBag(6145, h1, mode="sum", padding_idx=6144)
                with torch.no_grad():
                    nn.init.normal_(self.emb_hk8.weight, std=0.5 / math.sqrt(6144))
                    self.emb_hk8.weight[6144].zero_()
                self.register_buffer("hk8_lut", hk8_lut)

    def _n_factor_tables(self) -> int:
        n = 1
        if self.factorizer:
            n += 1
            if hasattr(self, "emb_hk8"):
                n += 1
        return n

    def _accumulate(self, idx: torch.Tensor) -> torch.Tensor:
        acc = self.emb(idx)
        if self.factorizer:
            idx_l = idx.long() if idx.dtype != torch.int64 else idx
            acc = acc + self.emb_ps(self.ps_lut[idx_l])
            if hasattr(self, "emb_hk8"):
                acc = acc + self.emb_hk8(self.hk8_lut[idx_l])
        return acc + self.b1

    @torch.no_grad()
    def clamp_weights_(self):
        share = W1_CLIP / float(self._n_factor_tables())
        self.emb.weight.clamp_(-share, share)
        self.emb.weight[self.inp].zero_()
        if self.factorizer:
            self.emb_ps.weight.clamp_(-share, share)
            self.emb_ps.weight[768].zero_()
            if hasattr(self, "emb_hk8"):
                self.emb_hk8.weight.clamp_(-share, share)
                self.emb_hk8.weight[6144].zero_()
        self.b1.clamp_(-B1_CLIP, B1_CLIP)
        self.w2.clamp_(-W2_CLIP, W2_CLIP)

    def folded_w1(self) -> torch.Tensor:
        w = self.emb.weight[: self.inp]
        if self.factorizer:
            w = w + self.emb_ps.weight[self.ps_lut[: self.inp]]
            if hasattr(self, "emb_hk8"):
                w = w + self.emb_hk8.weight[self.hk8_lut[: self.inp]]
        return w

    def forward(self, idx_us: torch.Tensor, idx_them: torch.Tensor, bucket: torch.Tensor) -> torch.Tensor:
        acc_us = self._accumulate(idx_us)
        acc_them = self._accumulate(idx_them)

        act_us = acc_us.clamp(0.0, 1.0)
        act_us = act_us * act_us
        act_them = acc_them.clamp(0.0, 1.0)
        act_them = act_them * act_them

        h = torch.cat([act_us, act_them], dim=1)
        w = self.w2[bucket]
        b = self.b2[bucket]
        return (h * w).sum(dim=1) + b


class WeightEMA:
    def __init__(self, model: nn.Module, decay: float):
        self.decay = decay
        self.names: List[str] = []
        self.params: List[torch.Tensor] = []
        self.shadows: List[torch.Tensor] = []
        for k, v in model.named_parameters():
            if v.is_floating_point():
                self.names.append(k)
                self.params.append(v)
                self.shadows.append(v.detach().clone())

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        if self.decay <= 0.0 or not self.shadows:
            return
        torch._foreach_mul_(self.shadows, self.decay)
        torch._foreach_add_(self.shadows, self.params, alpha=1.0 - self.decay)

    def copy_to(self, model: nn.Module) -> None:
        current = model.state_dict()
        for k, s in zip(self.names, self.shadows):
            current[k] = s
        model.load_state_dict(current, strict=True)

    def state_dict(self):
        return {k: s.detach().cpu().clone() for k, s in zip(self.names, self.shadows)}

    def load_state_dict(self, state, device) -> None:
        for i, k in enumerate(self.names):
            if k in state:
                v = state[k]
                self.shadows[i] = v.detach().to(
                    device=self.shadows[i].device, dtype=self.shadows[i].dtype
                ).clone()


# ---------------------------------------------------------------------------
# Pinned-Memory Async Batch Prefetcher (keeps Kaggle 2xT4 saturated)
# ---------------------------------------------------------------------------

class AsyncBatchIter:
    def __init__(
        self,
        feat_us: ArrayLike,
        feat_them: ArrayLike,
        out_bkt: ArrayLike,
        cp: ArrayLike,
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
                    fu = torch.from_numpy(take_rows(self.feat_us, sl).astype(np.int64))
                    ft = torch.from_numpy(take_rows(self.feat_them, sl).astype(np.int64))
                    ob = torch.from_numpy(take_rows(self.out_bkt, sl).astype(np.int64))
                    yb = torch.from_numpy(np.asarray(take_rows(self.cp, sl), dtype=np.float32))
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
    w1 = model.folded_w1().detach().cpu().float().numpy()
    b1 = model.b1.detach().cpu().float().numpy()
    w2 = model.w2.detach().cpu().float().numpy()
    b2 = model.b2.detach().cpu().float().numpy()

    for name, arr in (("w1", w1), ("b1", b1), ("w2", w2), ("b2", b2)):
        if not np.isfinite(arr).all():
            raise SystemExit(f"quantize: {name} contains NaN/Inf; aborting")

    w1q = np.clip(np.round(w1 * QA), -32767, 32767).astype("<i2")
    b1q = np.clip(np.round(b1 * QA), -32767, 32767).astype("<i2")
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


def init_model_from_v4_bin(model: C0NNUE04, bin_path: str) -> None:
    """Bit-exact float32 initialization from a quantized C0NNUE04 .bin file."""
    inp, h1, buckets, qa, qb, scale, w1, b1, w2, b2 = load_v4_bin(bin_path)
    if inp != model.inp or h1 != model.h1 or buckets != model.buckets:
        raise SystemExit(
            f"--init-from-bin shape mismatch: bin=({inp},{h1},{buckets}) "
            f"model=({model.inp},{model.h1},{model.buckets})"
        )
    if qa != QA or qb != QB or scale != SCALE:
        raise SystemExit(f"--init-from-bin quant mismatch: ({qa},{qb},{scale}) != ({QA},{QB},{SCALE})")
    if model.factorizer:
        raise SystemExit(
            "--init-from-bin requires --no-factorizer so folded W1 weights are not clipped to W1_CLIP/3"
        )
    with torch.no_grad():
        model.emb.weight[:inp].copy_(
            torch.from_numpy(w1.astype(np.float32) / float(QA)).to(model.emb.weight.device)
        )
        model.emb.weight[inp].zero_()
        model.b1.copy_(torch.from_numpy(b1.astype(np.float32) / float(QA)).to(model.b1.device))
        model.w2.copy_(torch.from_numpy(w2.astype(np.float32) / float(QB)).to(model.w2.device))
        model.b2.copy_(
            torch.from_numpy(b2.astype(np.float32) / float(QA * QB)).to(model.b2.device)
        )


def eval_v4_int_white_pov(bin_path: str, fen: str) -> int:
    """Bit-exact Python mirror of rust/chess0-rs/src/nnue.rs eval_v4_bucket."""
    inp, h1, buckets, qa, qb, scale, w1, b1, w2, b2 = load_v4_bin(bin_path)
    features = INP_FEATURES.get(inp)
    if features is None:
        raise SystemExit(f"unsupported C0NNUE04 input size {inp}")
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


def atomic_torch_save(obj, path: str) -> None:
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def wsd_lr(step: int, total: int, warmup: int, decay_frac: float, lr: float, lr_min: float) -> float:
    if total <= 0:
        return lr
    if step < warmup:
        return lr * float(step + 1) / float(max(1, warmup))
    if decay_frac <= 0.0:
        return lr
    decay_steps = max(1, int(total * decay_frac))
    decay_start = max(warmup, total - decay_steps)
    if step < decay_start:
        return lr
    t = float(step - decay_start) / float(max(1, total - decay_start))
    t = min(1.0, max(0.0, t))
    return lr_min + 0.5 * (lr - lr_min) * (1.0 + math.cos(math.pi * t))


def cosine_lr(step: int, total: int, lr: float, lr_min: float) -> float:
    if total <= 1:
        return lr
    t = min(1.0, float(step) / float(total))
    return lr_min + 0.5 * (lr - lr_min) * (1.0 + math.cos(math.pi * t))


def set_lr(opt: torch.optim.Optimizer, lr: float) -> None:
    for g in opt.param_groups:
        g["lr"] = lr


def adamw_param_groups(model: C0NNUE04, weight_decay: float):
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


def resolve_hf_manifest(spec: str) -> List[str]:
    spec = spec.strip()
    if spec == "test80-9b":
        return list(HF_TEST80_9B)
    if spec == "test80-ft":
        return list(HF_TEST80_FT)
    return [u.strip() for u in spec.split(",") if u.strip()]


def expand_local_paths(spec: str) -> List[str]:
    out: List[str] = []
    for p in [x.strip() for x in spec.split(",") if x.strip()]:
        m = sorted(glob.glob(p, recursive=True))
        out.extend(m if m else [p])
    return out


class FeederLib:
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

    def create(self, paths: Sequence[str], king_buckets: int, out_buckets: int, threads: int, reservoir: int, seed: int):
        csv = ",".join(paths).encode("utf-8")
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


class FeederBatchPrefetcher:
    def __init__(self, feeder: FeederLib, ptr, batch: int, pin_memory: bool):
        self.feeder = feeder
        self.ptr = ptr
        self.batch = batch
        self.pin_memory = pin_memory
        self.q: queue.Queue = queue.Queue(maxsize=4)
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        fu = np.empty((self.batch, 32), dtype=np.uint16)
        ft = np.empty((self.batch, 32), dtype=np.uint16)
        ob = np.empty(self.batch, dtype=np.uint8)
        cp = np.empty(self.batch, dtype=np.int16)
        wdl = np.empty(self.batch, dtype=np.uint8)
        try:
            while not self.stop.is_set():
                n = self.feeder.next_batch(self.ptr, self.batch, fu, ft, ob, cp, wdl)
                if n <= 0:
                    break
                # HalfK32 max index is 24576 <= 32767 (int16::MAX), so int16 view is lossless
                # and cuts PCIe H2D transfer by 4x vs int64 while avoiding triple CPU copies.
                t_fu = torch.from_numpy(fu[:n].view(np.int16).copy())
                t_ft = torch.from_numpy(ft[:n].view(np.int16).copy())
                t_ob = torch.from_numpy(ob[:n].copy())
                t_cp = torch.from_numpy(cp[:n].copy())
                t_wdl = torch.from_numpy(wdl[:n].copy())
                if self.pin_memory:
                    t_fu = t_fu.pin_memory()
                    t_ft = t_ft.pin_memory()
                    t_ob = t_ob.pin_memory()
                    t_cp = t_cp.pin_memory()
                    t_wdl = t_wdl.pin_memory()
                item = (t_fu, t_ft, t_ob, t_cp, t_wdl)
                while not self.stop.is_set():
                    try:
                        self.q.put(item, timeout=0.05)
                        break
                    except queue.Full:
                        continue
        finally:
            while not self.stop.is_set():
                try:
                    self.q.put(None, timeout=0.05)
                    break
                except queue.Full:
                    continue

    def __iter__(self):
        while True:
            item = self.q.get()
            if item is None:
                break
            yield item

    def close(self):
        self.stop.set()
        self.feeder.stop(self.ptr)
        while self.thread.is_alive():
            try:
                self.q.get_nowait()
            except queue.Empty:
                pass
            self.thread.join(timeout=0.05)
        while True:
            try:
                self.q.get_nowait()
            except queue.Empty:
                break


class CyclingFeeder:
    """Auto-looping shuffled feeder for continuously mixing local DAgger/self-play NDD1 data."""

    def __init__(
        self,
        feeder: FeederLib,
        paths: List[str],
        king_buckets: int,
        out_buckets: int,
        threads: int,
        reservoir: int,
        batch_size: int,
        pin_memory: bool,
        seed: int,
    ):
        self.feeder = feeder
        self.paths = paths
        self.king_buckets = king_buckets
        self.out_buckets = out_buckets
        self.threads = max(1, threads)
        self.reservoir = max(1024, reservoir)
        self.batch_size = max(1, batch_size)
        self.pin_memory = pin_memory
        self.seed = seed
        self.ptr = None
        self.pref: Optional[FeederBatchPrefetcher] = None
        self.it = None
        self._open()

    def _open(self) -> None:
        self._close_inner()
        self.ptr = self.feeder.create(
            self.paths, self.king_buckets, self.out_buckets, self.threads, self.reservoir, self.seed
        )
        self.pref = FeederBatchPrefetcher(self.feeder, self.ptr, self.batch_size, self.pin_memory)
        self.it = iter(self.pref)

    def _close_inner(self) -> None:
        if self.pref is not None:
            self.pref.close()
            self.pref = None
        if self.ptr is not None:
            self.feeder.destroy(self.ptr)
            self.ptr = None
        self.it = None

    def next_batch(self):
        for _ in range(2):
            if self.it is None:
                self._open()
            batch = next(self.it, None)
            if batch is not None:
                return batch
            self.seed += 100003
            self._open()
        return None

    def close(self) -> None:
        self._close_inner()


def download_shard(url: str, dest: str) -> None:
    os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
    part = dest + ".part"
    subprocess.check_call(
        [
            "curl",
            "-fSL",
            "--retry",
            "5",
            "--retry-delay",
            "5",
            "--connect-timeout",
            "30",
            "-C",
            "-",
            "-o",
            part,
            url,
        ]
    )
    if (not os.path.isfile(part)) or os.path.getsize(part) <= 1024:
        raise SystemExit(f"download failed or too small: {part}")
    os.replace(part, dest)


# ---------------------------------------------------------------------------
# Main Training Loop
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="Train C0NNUE04 (Kaggle 2xT4 optimized)")
    ap.add_argument("--data", default="", help="NDD1 .bin (comma/glob) or .parquet glob")
    ap.add_argument("--predecoded", default="", help="comma-separated --decode-only chunk dirs")
    ap.add_argument("--features", choices=("ps", "halfk8", "halfk16", "halfk32"), default="halfk8")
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
    ap.add_argument("--factorizer", dest="factorizer", action="store_true", default=None)
    ap.add_argument("--no-factorizer", dest="factorizer", action="store_false")
    ap.add_argument("--loss-power", type=float, default=2.6)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--schedule", choices=("wsd", "cosine"), default="wsd")
    ap.add_argument("--warmup-steps", type=int, default=2000)
    ap.add_argument("--decay-frac", type=float, default=0.20)
    ap.add_argument("--ema-decay", type=float, default=0.999)
    ap.add_argument("--binpack", default="", help="comma/glob local .binpack, .binpack.zst, or NDD1 .bin")
    ap.add_argument("--hf-manifest", default="", help='HF URLs or preset "test80-9b"')
    ap.add_argument("--feeder-lib", default="", help="path to libchess0_feeder.so")
    ap.add_argument("--scratch-dir", default="/kaggle/tmp/hf_shards")
    ap.add_argument("--total-positions", type=int, default=0)
    ap.add_argument("--superbatch-size", type=int, default=100_000_000)
    ap.add_argument("--max-hours", type=float, default=11.2)
    ap.add_argument("--feeder-threads", type=int, default=4)
    ap.add_argument("--reservoir", type=int, default=1_048_576)
    ap.add_argument("--init-from-bin", default="", help="Init float weights bit-exactly from C0NNUE04 .bin (requires --no-factorizer)")
    ap.add_argument("--mix-local", default="", help="Local NDD1/binpack file(s) continuously mixed into streaming batches (DAgger)")
    ap.add_argument("--mix-ratio", type=float, default=0.20, help="Fraction of each batch from --mix-local (0.0..0.9)")
    args = ap.parse_args()

    if args.h1 <= 0 or args.h1 > 512 or (args.h1 % 16) != 0:
        raise SystemExit("--h1 must be a multiple of 16 in [16, 512]")
    if not (1 <= args.buckets <= 8):
        raise SystemExit("--buckets must be in [1, 8]")
    if args.factorizer is None:
        args.factorizer = args.features.startswith("halfk")

    WORLD_SIZE = int(os.environ.get("WORLD_SIZE", "1"))
    RANK = int(os.environ.get("RANK", "0"))
    LOCAL_RANK = int(os.environ.get("LOCAL_RANK", "0"))
    is_main = RANK == 0

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if WORLD_SIZE > 1:
        np.random.seed(args.seed + RANK * 10007)
        torch.manual_seed(args.seed + RANK * 10007)

    inp = FEATURE_INP[args.features]
    streaming = bool(args.binpack or args.hf_manifest)

    feat_us = feat_them = out_bkt = cp = wdl = None
    has_wdl = False
    if not streaming:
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
            raise SystemExit("pass --data, --predecoded, --binpack, or --hf-manifest")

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
    use_amp = use_cuda and not args.no_amp

    base_model = C0NNUE04(
        inp=inp, h1=args.h1, buckets=args.buckets, factorizer=args.factorizer
    ).to(dev)

    if args.init_from_bin and not args.resume:
        init_model_from_v4_bin(base_model, args.init_from_bin)
        if is_main:
            print(f"initialized C0NNUE04 float weights bit-exactly from {args.init_from_bin}")

    start_step = 0
    start_epoch = 0
    positions_seen = 0
    start_shard_idx = 0
    start_pass_idx = 0
    resume_opt = None
    resume_ema = None
    resume_scaler = None
    if args.resume:
        ckpt = torch.load(args.resume, map_location=dev)
        if isinstance(ckpt, dict) and "model" in ckpt:
            base_model.load_state_dict(ckpt["model"])
            resume_opt = ckpt.get("opt")
            resume_ema = ckpt.get("ema")
            resume_scaler = ckpt.get("scaler")
            start_step = int(ckpt.get("step", 0))
            start_epoch = int(ckpt.get("epoch", 0))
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
                adamw_param_groups(base_model, args.weight_decay),
                fused=True,
                **adamw_kwargs,
            )
        except (TypeError, RuntimeError):
            opt = torch.optim.AdamW(
                adamw_param_groups(base_model, args.weight_decay),
                **adamw_kwargs,
            )
    else:
        opt = torch.optim.AdamW(
            adamw_param_groups(base_model, args.weight_decay),
            **adamw_kwargs,
        )
    if resume_opt is not None:
        opt.load_state_dict(resume_opt)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    if resume_scaler is not None:
        scaler.load_state_dict(resume_scaler)
    ema = WeightEMA(base_model, args.ema_decay) if args.ema_decay > 0.0 else None
    if ema is not None and resume_ema is not None:
        ema.load_state_dict(resume_ema, dev)
    stream_cursor = {"shard_idx": start_shard_idx, "pass_idx": start_pass_idx}

    def compute_loss(pred: torch.Tensor, yb: torch.Tensor, wb: Optional[torch.Tensor]) -> torch.Tensor:
        p_wdl = torch.sigmoid(pred * (SCALE / args.wdl_scale))
        t_eval = torch.sigmoid(yb / args.wdl_scale)
        if wb is not None and args.wdl_lambda < 1.0:
            tgt = args.wdl_lambda * t_eval + (1.0 - args.wdl_lambda) * wb
        else:
            tgt = t_eval
        if abs(args.loss_power - 2.0) < 1e-12:
            return F.mse_loss(p_wdl, tgt)
        return torch.mean(torch.abs(p_wdl - tgt).pow(args.loss_power))

    def current_lr(step: int, total: int) -> float:
        if args.schedule == "cosine":
            return cosine_lr(step, total, args.lr, args.lr_min)
        return wsd_lr(step, total, args.warmup_steps, args.decay_frac, args.lr, args.lr_min)

    def train_step(fu, ft, ob, yb, wb, step, total_steps, split_at=0) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        fu = fu.to(dev, non_blocking=True)
        ft = ft.to(dev, non_blocking=True)
        ob = ob.to(dev, non_blocking=True)
        yb = yb.to(dev, non_blocking=True)
        wb_d = wb.to(dev, non_blocking=True) if wb is not None else None
        if fu.dtype != torch.int32 and fu.dtype != torch.int64:
            fu = fu.to(torch.int32)
        if ft.dtype != torch.int32 and ft.dtype != torch.int64:
            ft = ft.to(torch.int32)
        if ob.dtype != torch.int64:
            ob = ob.to(torch.int64)
        if yb.dtype != torch.float32:
            yb = yb.to(torch.float32)
        if wb_d is not None and wb_d.dtype != torch.float32:
            wb_d = wb_d.to(torch.float32) * 0.5
        set_lr(opt, current_lr(step, total_steps))
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            pred = model(fu, ft, ob)
            p_wdl = torch.sigmoid(pred * (SCALE / args.wdl_scale))
            t_eval = torch.sigmoid(yb / args.wdl_scale)
            if wb_d is not None and args.wdl_lambda < 1.0:
                tgt = args.wdl_lambda * t_eval + (1.0 - args.wdl_lambda) * wb_d
            else:
                tgt = t_eval
            if abs(args.loss_power - 2.0) < 1e-12:
                elem_loss = (p_wdl - tgt).pow(2)
            else:
                elem_loss = torch.abs(p_wdl - tgt).pow(args.loss_power)
            loss = elem_loss.mean()
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        base_model.clamp_weights_()
        if ema is not None and ((step + 1) % 8 == 0):
            ema.update(base_model)
        loss_val = loss.detach()
        if 0 < split_at < elem_loss.size(0):
            main_loss = elem_loss[:split_at].detach().mean()
            mix_loss = elem_loss[split_at:].detach().mean()
        else:
            main_loss = loss_val
            mix_loss = loss_val
        return loss_val, main_loss, mix_loss, int(fu.size(0))

    def export_weights():
        if not is_main:
            return
        if ema is not None:
            backup = {k: v.detach().clone() for k, v in base_model.state_dict().items()}
            ema.copy_to(base_model)
            quantize_and_save_v4(base_model, args.out)
            base_model.load_state_dict(backup)
        else:
            quantize_and_save_v4(base_model, args.out)

    def save_checkpoint(step: int, seen: int, epoch: int = 0) -> None:
        if not is_main:
            return
        payload = {
            "model": {k: v.detach().cpu().clone() for k, v in base_model.state_dict().items()},
            "ema": ema.state_dict() if ema is not None else None,
            "opt": opt.state_dict(),
            "step": step,
            "epoch": epoch,
            "positions_seen": seen,
            "shard_idx": int(stream_cursor["shard_idx"]),
            "pass_idx": int(stream_cursor["pass_idx"]),
            "scaler": scaler.state_dict(),
        }
        if args.checkpoint:
            atomic_torch_save(payload, args.checkpoint)

    def cleanup_ddp() -> None:
        if WORLD_SIZE > 1 and dist.is_initialized():
            dist.destroy_process_group()

    t_start = time.perf_counter()
    deadline = t_start + args.max_hours * 3600.0

    if streaming:
        if not args.feeder_lib:
            raise SystemExit("streaming mode requires --feeder-lib")
        feeder = FeederLib(args.feeder_lib)
        king_buckets = inp // 768
        local_paths = expand_local_paths(args.binpack) if args.binpack else []
        hf_urls = resolve_hf_manifest(args.hf_manifest) if args.hf_manifest else []
        target = args.total_positions if args.total_positions > 0 else 0
        total_steps = max(1, (target // max(1, args.batch)) if target else 1_000_000)
        step = start_step
        super_seen = 0
        if is_main:
            print(
                f"C0NNUE04 streaming: ({inp} -> {args.h1})x2 -> {args.buckets} buckets | "
                f"device={dev} (gpus={n_gpus}, amp={use_amp}) | factorizer={args.factorizer}"
            )

        per_rank_batch = max(1, args.batch // WORLD_SIZE) if WORLD_SIZE > 1 else args.batch
        feeder_threads = max(1, args.feeder_threads // WORLD_SIZE) if WORLD_SIZE > 1 else args.feeder_threads
        mix_paths = expand_local_paths(args.mix_local) if args.mix_local else []
        mixer: Optional[CyclingFeeder] = None
        main_batch = per_rank_batch
        if mix_paths and 0.0 < args.mix_ratio < 0.95:
            mix_batch = max(1, int(round(per_rank_batch * args.mix_ratio)))
            main_batch = max(1, per_rank_batch - mix_batch)
            mixer = CyclingFeeder(
                feeder,
                mix_paths,
                king_buckets,
                args.buckets,
                max(1, feeder_threads // 2),
                min(args.reservoir, 262_144),
                mix_batch,
                use_cuda,
                args.seed + RANK * 31337 + 777,
            )
            if is_main:
                print(
                    f"DAgger mix active: {mix_paths} | main_batch={main_batch} + mix_batch={mix_batch} per rank"
                )

        def ddp_any_flag(flag: bool) -> bool:
            if WORLD_SIZE <= 1:
                return flag
            t = torch.tensor([1 if flag else 0], dtype=torch.int32)
            dist.all_reduce(t, op=dist.ReduceOp.MAX, group=gloo_pg)
            return int(t.item()) != 0

        def run_paths(paths: List[str]) -> bool:
            nonlocal step, positions_seen, super_seen
            seed = (args.seed + RANK * 10007) if WORLD_SIZE > 1 else (args.seed + step)
            ptr = feeder.create(
                paths, king_buckets, args.buckets, feeder_threads, args.reservoir, seed
            )
            pref = FeederBatchPrefetcher(feeder, ptr, main_batch, use_cuda)
            try:
                model.train()
                t0 = time.perf_counter()
                loss_accum = torch.zeros((), dtype=torch.float64, device=dev)
                main_loss_acc = torch.zeros((), dtype=torch.float64, device=dev)
                mix_loss_acc = torch.zeros((), dtype=torch.float64, device=dev)
                seen = 0
                main_seen = 0
                mix_seen = 0
                it = iter(pref)
                while True:
                    batch = next(it, None)
                    stop_now = (time.perf_counter() >= deadline) or (
                        bool(target) and positions_seen >= target
                    )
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
                    main_n = fu.size(0)
                    split_at = 0
                    if mixer is not None:
                        mb = mixer.next_batch()
                        if mb is not None:
                            mfu, mft, mob, myb, mwb = mb
                            fu = torch.cat([fu, mfu], dim=0)
                            ft = torch.cat([ft, mft], dim=0)
                            ob = torch.cat([ob, mob], dim=0)
                            yb = torch.cat([yb, myb], dim=0)
                            wb = torch.cat([wb, mwb], dim=0)
                            split_at = main_n
                    loss_v, main_v, mix_v, bs = train_step(
                        fu, ft, ob, yb, wb, step, total_steps, split_at=split_at
                    )
                    step += 1
                    global_bs = bs * WORLD_SIZE
                    positions_seen += global_bs
                    super_seen += global_bs
                    loss_accum += loss_v.to(torch.float64) * bs
                    seen += bs
                    if split_at > 0:
                        mix_n = bs - split_at
                        main_loss_acc += main_v.to(torch.float64) * split_at
                        mix_loss_acc += mix_v.to(torch.float64) * mix_n
                        main_seen += split_at
                        mix_seen += mix_n
                    elif mixer is not None:
                        main_loss_acc += main_v.to(torch.float64) * bs
                        main_seen += bs
                    if super_seen >= args.superbatch_size:
                        dt = max(1e-6, time.perf_counter() - t0)
                        raw, kept = feeder.stats(ptr)
                        if is_main:
                            log = (
                                f"superbatch | pos {positions_seen:,} | "
                                f"loss {float(loss_accum.item()) / max(1, seen):.6f}"
                            )
                            if mixer is not None:
                                main_avg = float(main_loss_acc.item()) / max(1, main_seen)
                                mix_avg = float(mix_loss_acc.item()) / max(1, mix_seen)
                                log += f" | main {main_avg:.6f} mix {mix_avg:.6f}"
                            print(
                                f"{log} | lr {current_lr(step, total_steps):.2e} | "
                                f"{(seen * WORLD_SIZE) / dt:,.0f} pos/s | "
                                f"feeder raw={raw:,} kept={kept:,}"
                            )
                        save_checkpoint(step, positions_seen)
                        export_weights()
                        super_seen = 0
                        t0 = time.perf_counter()
                        loss_accum.zero_()
                        main_loss_acc.zero_()
                        mix_loss_acc.zero_()
                        seen = 0
                        main_seen = 0
                        mix_seen = 0
                return True
            finally:
                pref.close()
                feeder.destroy(ptr)

        try:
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
        finally:
            if mixer is not None:
                mixer.close()

        save_checkpoint(step, positions_seen)
        export_weights()
        if is_main and args.parity_check:
            print_parity_table(args.out)
        cleanup_ddp()
        return

    n = len(cp)
    perm = np.random.permutation(n)
    n_val = max(1, min(200_000, int(n * args.val_frac))) if n >= 20 else 0
    val_idx = perm[:n_val]
    trn_idx = perm[n_val:] if n_val > 0 else perm

    if is_main:
        print(
            f"C0NNUE04 training: ({inp} -> {args.h1})x2 -> {args.buckets} buckets | "
            f"device={dev} (gpus={n_gpus}, amp={use_amp}) | "
            f"train={len(trn_idx):,} val={len(val_idx):,} batch={args.batch} "
            f"wdl_blend={args.wdl_lambda if has_wdl else 1.0:.2f} factorizer={args.factorizer}"
        )

    steps_per_epoch = max(1, len(trn_idx) // args.batch)
    total_steps = max(1, args.epochs * steps_per_epoch)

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
    step = start_step

    for epoch in range(start_epoch + 1, args.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        loss_sum = 0.0
        seen = 0

        for fu, ft, ob, yb, wb in AsyncBatchIter(
            feat_us, feat_them, out_bkt, cp, wdl, trn_idx, args.batch, use_cuda, shuffle=True
        ):
            loss_v, _main_v, _mix_v, bs = train_step(fu, ft, ob, yb, wb, step, total_steps)
            step += 1
            positions_seen += bs
            loss_sum += float(loss_v.item()) * bs
            seen += bs

        dt = max(1e-6, time.perf_counter() - t0)
        val_l = eval_val()
        if val_l <= best_val:
            best_val = val_l
            save_checkpoint(step, positions_seen, epoch)

        if is_main:
            print(
                f"epoch {epoch:02d}/{args.epochs} | train {loss_sum / max(1, seen):.6f} | "
                f"val {val_l:.6f} | lr {current_lr(step, total_steps):.2e} | {seen / dt:,.0f} pos/s ({dt:.2f}s)"
            )

    export_weights()
    if is_main and args.parity_check:
        print_parity_table(args.out)
    cleanup_ddp()


if __name__ == "__main__":
    main()
