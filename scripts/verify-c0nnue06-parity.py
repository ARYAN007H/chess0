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

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "training"))
from train_c0nnue04 import INP_FEATURES, PARITY_FENS, codes_batch_to_features, fen_to_codes  # noqa: E402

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
