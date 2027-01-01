#!/usr/bin/env python3
"""
Production-grade OpenBench/Spall SPSA Search Tuner for Chess0 (`--features tune`).

Reads the exact parameter manifest straight from `chess0-cli spsa-params`, runs paired
mirrored `fastchess` games (`theta+` vs `theta-`) with `option.Tune_<param>=<val>`,
applies scale-normalized Spall SPSA updates (`alpha=0.602, gamma=0.101`), checkpoints
atomically after every iteration, and emits copy-pasteable `params_tuned.rs` overrides.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import subprocess
import sys
import time
from typing import Any, Dict, List, Tuple

RESULT_RE = re.compile(
    r"Games:\s*(\d+),\s*Wins:\s*(\d+),\s*Losses:\s*(\d+),\s*Draws:\s*(\d+)"
)


def load_manifest(engine_bin: str) -> List[Dict[str, Any]]:
    raw = subprocess.check_output([engine_bin, "spsa-params"], text=True)
    data = json.loads(raw)
    if not isinstance(data, list) or not data:
        raise SystemExit("spsa-params returned empty manifest")
    return data


def format_rust_block(manifest: List[Dict[str, Any]], theta: Dict[str, float]) -> str:
    lines = ["define_tunable_params! {"]
    for p in manifest:
        name = p["name"]
        val = int(round(theta[name]))
        val = max(int(p["min"]), min(int(p["max"]), val))
        is_lmr = "true" if name in ("lmr_base", "lmr_div") else "false"
        lines.append(
            f'    {name:<19} "{name}",'
            f'{" " * max(1, 20 - len(name))}{val:>5}, {int(p["min"]):>5}, {int(p["max"]):>5}, {int(p["c_end"]):>4}, {is_lmr};'
        )
    lines.append("}")
    return "\n".join(lines) + "\n"


def run_paired_match(
    fastchess: str,
    engine_bin: str,
    nnue_path: str,
    book: str,
    tc: str,
    hash_mb: int,
    rounds: int,
    concurrency: int,
    theta_plus: Dict[str, int],
    theta_minus: Dict[str, int],
) -> Tuple[int, int, int]:
    cmd = [fastchess]

    for tag, opts in (("Plus", theta_plus), ("Minus", theta_minus)):
        cmd += [
            "-engine",
            f"cmd={engine_bin}",
            f"args=--nnue {nnue_path}",
            f"name=Chess0-{tag}",
            f"option.Hash={hash_mb}",
            "option.Threads=1",
        ]
        for uci_key, val in opts.items():
            cmd.append(f"option.{uci_key}={val}")

    cmd += [
        "-each",
        f"tc={tc}",
        "timemargin=200",
        "-openings",
        f"file={book}",
        "format=pgn",
        "order=random",
        "-rounds",
        str(rounds),
        "-repeat",
        "-concurrency",
        str(concurrency),
        "-recover",
        "-draw",
        "movenumber=40",
        "movecount=8",
        "score=10",
        "-resign",
        "movecount=4",
        "score=700",
        "-ratinginterval",
        str(max(1, rounds * 2)),
    ]

    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    matches = RESULT_RE.findall(proc.stdout)
    if not matches:
        tail = "\n".join(proc.stdout.splitlines()[-30:])
        raise RuntimeError(f"fastchess produced no Games/Wins/Losses/Draws line:\n{tail}")
    _, w, l, d = matches[-1]
    return int(w), int(l), int(d)


def save_state(path: str, payload: Dict[str, Any]) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp, path)


def main() -> None:
    ap = argparse.ArgumentParser(description="SPSA Search Parameter Tuner for Chess0")
    ap.add_argument("--engine", required=True, help="Path to chess0-cli built with --features tune")
    ap.add_argument("--nnue", required=True, help="Path to C0NNUE04 .bin network")
    ap.add_argument("--fastchess", default="fastchess", help="Path to fastchess binary")
    ap.add_argument("--book", required=True, help="Path to opening book (.pgn)")
    ap.add_argument("--tc", default="2+0.02", help="Time control per game")
    ap.add_argument("--hash-mb", type=int, default=32, help="Hash MB per engine")
    ap.add_argument("--iterations", type=int, default=200, help="Total SPSA iterations")
    ap.add_argument("--rounds", type=int, default=8, help="Paired rounds per iteration (2*rounds games)")
    ap.add_argument("--concurrency", type=int, default=4, help="Parallel fastchess games")
    ap.add_argument("--r-end", type=float, default=0.002, help="End learning rate ratio (OpenBench standard 0.002)")
    ap.add_argument("--alpha", type=float, default=0.602, help="Spall step-size decay exponent")
    ap.add_argument("--gamma", type=float, default=0.101, help="Spall perturbation decay exponent")
    ap.add_argument("--seed", type=int, default=20270101)
    ap.add_argument("--state", default="spsa_state.json", help="Checkpoint JSON file")
    ap.add_argument("--resume", action="store_true", help="Resume from --state if it exists")
    ap.add_argument("--out-rust", default="params_tuned.rs", help="Output Rust macro snippet")
    ap.add_argument("--max-minutes", type=float, default=50.0, help="Graceful wall-clock budget in minutes")
    args = ap.parse_args()

    manifest = load_manifest(args.engine)
    rng = random.Random(args.seed)

    start_iter = 1
    total_games = 0
    theta: Dict[str, float] = {p["name"]: float(p["default"]) for p in manifest}

    if args.resume and os.path.isfile(args.state):
        with open(args.state, "r", encoding="utf-8") as f:
            st = json.load(f)
        start_iter = int(st.get("iteration", 0)) + 1
        total_games = int(st.get("total_games", 0))
        saved_theta = st.get("theta", {})
        for p in manifest:
            if p["name"] in saved_theta:
                theta[p["name"]] = float(saved_theta[p["name"]])
        print(f"Resumed SPSA state from {args.state} at iter={start_iter} ({total_games} games)", flush=True)

    N = max(1, args.iterations)
    A = 0.1 * N
    t0 = time.perf_counter()
    deadline = t0 + args.max_minutes * 60.0

    print(
        f"SPSA Tune: {len(manifest)} params | iters={start_iter}..{N} | "
        f"{args.rounds * 2} games/iter @ tc={args.tc} (concurrency={args.concurrency})",
        flush=True,
    )

    last_iter = start_iter - 1
    for k in range(start_iter, N + 1):
        if time.perf_counter() >= deadline:
            print(f"Reached --max-minutes={args.max_minutes:.1f}; stopping cleanly.", flush=True)
            break

        c_scale = (float(N) / float(k)) ** args.gamma
        a_scale = ((A + float(N)) / (A + float(k))) ** args.alpha

        delta: Dict[str, int] = {}
        c_k: Dict[str, float] = {}
        theta_plus: Dict[str, int] = {}
        theta_minus: Dict[str, int] = {}

        for p in manifest:
            name = p["name"]
            uci = p["uci"]
            lo = int(p["min"])
            hi = int(p["max"])
            ck = max(1.0, float(p["c_end"]) * c_scale)
            d = 1 if rng.getrandbits(1) else -1
            delta[name] = d
            c_k[name] = ck
            theta_plus[uci] = max(lo, min(hi, int(round(theta[name] + ck * d))))
            theta_minus[uci] = max(lo, min(hi, int(round(theta[name] - ck * d))))

        w, l, d_cnt = run_paired_match(
            args.fastchess,
            args.engine,
            args.nnue,
            args.book,
            args.tc,
            args.hash_mb,
            args.rounds,
            args.concurrency,
            theta_plus,
            theta_minus,
        )
        n_g = max(1, w + l + d_cnt)
        total_games += n_g
        diff = float(w - l) / float(n_g)  # in [-1.0, +1.0], proportional to Elo gradient

        if diff != 0.0:
            for p in manifest:
                name = p["name"]
                lo = float(p["min"])
                hi = float(p["max"])
                c_end = float(p["c_end"])
                ck = c_k[name]
                # OpenBench-normalized step: R_k = r_end * c_end^2 * a_scale
                step_k = args.r_end * (c_end * c_end) * a_scale * (diff / (2.0 * ck * float(delta[name])))
                # Guard single-step jumps to <= 2.5 * c_end
                max_jump = 2.5 * c_end
                step_k = max(-max_jump, min(max_jump, step_k))
                theta[name] = max(lo, min(hi, theta[name] + step_k))

        last_iter = k
        elapsed_m = (time.perf_counter() - t0) / 60.0
        print(
            f"iter {k:4d}/{N} | W-L-D {w:2d}-{l:2d}-{d_cnt:2d} (diff={diff:+.3f}) | "
            f"games={total_games:5d} | {elapsed_m:5.1f}m | "
            f"rfp=({theta['rfp_imp']:.1f},{theta['rfp_nonimp']:.1f}) "
            f"lmr=({theta['lmr_base']:.0f},{theta['lmr_div']:.0f}) "
            f"razor={theta['razor_mult']:.1f} corr_p={theta['corr_pawn_w']:.1f}",
            flush=True,
        )

        save_state(
            args.state,
            {
                "iteration": last_iter,
                "total_games": total_games,
                "tc": args.tc,
                "r_end": args.r_end,
                "theta": theta,
                "manifest": manifest,
            },
        )

    rust_code = format_rust_block(manifest, theta)
    with open(args.out_rust, "w", encoding="utf-8") as f:
        f.write(rust_code)
    print(f"\nWrote tuned Rust parameter block -> {args.out_rust}\n")
    print(rust_code)


if __name__ == "__main__":
    main()
