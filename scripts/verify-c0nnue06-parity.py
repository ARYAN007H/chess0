#!/usr/bin/env python3
"""Strict 0-cp bit-exact verification gate for C0NNUE06 (Python <-> Native AVX2/AVX-512 <-> Lazy AccStack)."""
from __future__ import annotations

import os
import re
import struct
import subprocess
import sys
import tempfile

import numpy as np

FEATURE_INP = {
    "ps": 768,
    "halfk8": 6144,
    "halfk16": 12288,
    "halfk32": 24576,
}
INP_FEATURES = {v: k for k, v in FEATURE_INP.items()}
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


def fen_to_codes(fen: str):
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


def codes_batch_to_features(codes: np.ndarray, stm: np.ndarray, features: str, buckets: int):
    n = codes.shape[0]
    inp = FEATURE_INP[features]
    king_buckets = inp // 768
    sq = np.arange(64, dtype=np.int32)[None, :]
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


MAGIC_V6 = b"C0NNUE06"
FLAG_V6_PSQT = 1
QA, QW, Q_ACC, SCALE, PSQT_Q = 255, 64, 8192, 400, 16
L1_OUT, L2_IN, L2_OUT = 16, 32, 32


def div_round_int(num: int, den: int) -> int:
    two_den = den << 1
    adj = (num << 1) + den
    return adj // two_den if adj >= 0 else -((-adj + two_den - 1) // two_den)


def build_test_net(path: str, inp: int = 24576, h1: int = 256, buckets: int = 8) -> dict:
    rng = np.random.default_rng(20270102)
    w1 = rng.integers(-180, 220, size=(inp, h1), dtype=np.int16)
    b1 = rng.integers(-60, 140, size=(h1,), dtype=np.int16)
    psqt = rng.integers(-400, 400, size=(inp, buckets), dtype=np.int16)
    wl1 = rng.integers(-127, 128, size=(buckets, h1, L1_OUT), dtype=np.int8)
    bl1 = rng.integers(-12000, 18000, size=(buckets, L1_OUT), dtype=np.int32)
    wl2 = rng.integers(-127, 128, size=(buckets, L2_OUT, L2_IN), dtype=np.int8)
    bl2 = rng.integers(-8000, 14000, size=(buckets, L2_OUT), dtype=np.int32)
    wl3 = rng.integers(-127, 128, size=(buckets, L2_OUT), dtype=np.int8)
    bl3 = rng.integers(-4000, 4000, size=(buckets,), dtype=np.int32)

    header = MAGIC_V6 + struct.pack(
        "<IIIhhhHHH", inp, h1, buckets, QA, QW, SCALE, FLAG_V6_PSQT, L1_OUT, L2_OUT
    )
    with open(path, "wb") as f:
        f.write(header)
        f.write(w1.astype("<i2").tobytes())
        f.write(b1.astype("<i2").tobytes())
        f.write(psqt.astype("<i2").tobytes())
        f.write(wl1.astype("<i1").tobytes())
        f.write(bl1.astype("<i4").tobytes())
        f.write(wl2.astype("<i1").tobytes())
        f.write(bl2.astype("<i4").tobytes())
        f.write(wl3.astype("<i1").tobytes())
        f.write(bl3.astype("<i4").tobytes())
    return dict(inp=inp, h1=h1, buckets=buckets, w1=w1, b1=b1, psqt=psqt, wl1=wl1, bl1=bl1, wl2=wl2, bl2=bl2, wl3=wl3, bl3=bl3)


def eval_ref(net: dict, fen: str) -> int:
    inp, h1, buckets = net["inp"], net["h1"], net["buckets"]
    half = h1 // 2
    codes, stm = fen_to_codes(fen)
    assert codes is not None
    fu, ft, ob = codes_batch_to_features(codes[None, :], np.array([stm], dtype=np.uint8), INP_FEATURES[inp], buckets)
    us_idx = fu[0][fu[0] < inp]
    th_idx = ft[0][ft[0] < inp]
    bkt = int(ob[0])

    c_us = np.clip(net["b1"].astype(np.int64) + net["w1"][us_idx].astype(np.int64).sum(axis=0), 0, QA)
    c_th = np.clip(net["b1"].astype(np.int64) + net["w1"][th_idx].astype(np.int64).sum(axis=0), 0, QA)
    ft_out = np.concatenate([(c_us[:half] * c_us[half:]) >> 9, (c_th[:half] * c_th[half:]) >> 9]).astype(np.int64)

    l1_raw = net["bl1"][bkt].astype(np.int64) + ft_out @ net["wl1"][bkt].astype(np.int64)
    fwd_skip = int(l1_raw[15])
    l1_act = np.zeros(L2_IN, dtype=np.int64)
    for j in range(15):
        c = max(0, min(127, int(l1_raw[j]) >> 6))
        l1_act[j] = (c * c) >> 7
        l1_act[16 + j] = c

    l2_raw = net["bl2"][bkt].astype(np.int64) + net["wl2"][bkt].astype(np.int64) @ l1_act
    l2_act = np.zeros(L2_OUT, dtype=np.int64)
    for k in range(L2_OUT):
        c = max(0, min(127, int(l2_raw[k]) >> 6))
        l2_act[k] = (c * c) >> 7

    pos_val = int(net["bl3"][bkt]) + int((net["wl3"][bkt].astype(np.int64) * l2_act).sum()) + fwd_skip
    cp = div_round_int(pos_val * SCALE, Q_ACC)
    pq_us = int(net["psqt"][us_idx, bkt].astype(np.int64).sum())
    pq_th = int(net["psqt"][th_idx, bkt].astype(np.int64).sum())
    cp += div_round_int(pq_us - pq_th, 2 * PSQT_Q)
    return cp if stm == 0 else -cp


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("usage: verify-c0nnue06-parity.py <chess0-cli-path> [h1]")
    cli = sys.argv[1]
    h1 = int(sys.argv[2]) if len(sys.argv) > 2 else 1024
    with tempfile.TemporaryDirectory() as td:
        bin_path = os.path.join(td, f"c0nnue06-test-{h1}.bin")
        net = build_test_net(bin_path, inp=24576, h1=h1, buckets=8)
        expected = {fen: eval_ref(net, fen) for fen in PARITY_FENS}
        out = subprocess.check_output([cli, "nnue-parity", bin_path], text=True)
        got = {}
        for line in out.splitlines():
            m = re.match(r"^PARITY\s+(-?\d+)\s+\|\s+(.+)$", line.strip())
            if m:
                got[m.group(2).strip()] = int(m.group(1))
        if "LAZY_PARITY_OK" not in out:
            print(out)
            raise SystemExit("FAIL: missing LAZY_PARITY_OK from Rust C0NNUE06!")
        for fen, exp in expected.items():
            if fen not in got:
                raise SystemExit(f"FAIL: missing PARITY line for {fen}")
            if got[fen] != exp:
                raise SystemExit(f"FAIL: C0NNUE06 mismatch on {fen}: py={exp} vs rust={got[fen]}")
        print(
            f"PASS [C0NNUE06 HalfK32-{h1} 3-Layer+Pairwise+PSQT]: 5/5 FENs 0-cp BIT-EXACT "
            f"(py==rust: {[expected[f] for f in PARITY_FENS]}) + 24-ply LAZY_PARITY_OK"
        )


if __name__ == "__main__":
    main()
