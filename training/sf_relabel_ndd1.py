#!/usr/bin/env python3
"""
Fast multi-process Stockfish DAgger relabeler for 36-byte NDD1 files.

Reads self-play positions directly from NDD1, evaluates each position with
Stockfish (`go nodes N` or `go depth D`), and writes a new NDD1 file with
Stockfish STM-POV centipawn labels while preserving the original game WDL
outcome byte. No intermediate FEN files required.
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import struct
import subprocess
import time
from typing import List, Optional, Tuple

MAGIC = b"NDD1"
RECORD_BYTES = 36
PIECE_CHARS = "PNBRQKpnbrqk"


def decode_ndd1_to_fen(rec: bytes) -> Optional[str]:
    stm = rec[0]
    if stm > 1:
        return None
    board = [15] * 64
    for bi in range(32):
        b = rec[1 + bi]
        board[bi * 2] = b & 0x0F
        board[bi * 2 + 1] = (b >> 4) & 0x0F

    rows: List[str] = []
    for rank in range(7, -1, -1):
        row = ""
        empty = 0
        base = rank * 8
        for file in range(8):
            code = board[base + file]
            if code == 15:
                empty += 1
            elif code < 12:
                if empty:
                    row += str(empty)
                    empty = 0
                row += PIECE_CHARS[code]
            else:
                return None
        if empty:
            row += str(empty)
        rows.append(row)

    castling = ""
    if board[4] == 5 and board[7] == 3:
        castling += "K"
    if board[4] == 5 and board[0] == 3:
        castling += "Q"
    if board[60] == 11 and board[63] == 9:
        castling += "k"
    if board[60] == 11 and board[56] == 9:
        castling += "q"
    if not castling:
        castling = "-"

    return f"{'/'.join(rows)} {'w' if stm == 0 else 'b'} {castling} - 0 1"


def _worker_relabel(
    args: Tuple[int, str, int, int, str, int, int, int, int]
) -> Tuple[int, str, int, int]:
    wid, inp_path, start_idx, end_idx, sf_bin, nodes, depth, hash_mb, max_cp = args
    part_path = f"{inp_path}.sfpart.{wid}"
    proc = subprocess.Popen(
        [sf_bin],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        bufsize=1,
    )
    assert proc.stdin is not None and proc.stdout is not None

    def send(cmd: str) -> None:
        proc.stdin.write(cmd + "\n")
        proc.stdin.flush()

    send("uci")
    for line in proc.stdout:
        if line.strip() == "uciok":
            break
    send("setoption name Threads value 1")
    send(f"setoption name Hash value {hash_mb}")
    send("isready")
    for line in proc.stdout:
        if line.strip() == "readyok":
            break

    go_cmd = f"go depth {depth}" if depth > 0 else f"go nodes {nodes}"
    kept = 0
    dropped = 0
    buf = bytearray()

    try:
        with open(inp_path, "rb") as fin, open(part_path, "wb") as fout:
            fin.seek(8 + start_idx * RECORD_BYTES)
            for _ in range(end_idx - start_idx):
                rec = fin.read(RECORD_BYTES)
                if len(rec) < RECORD_BYTES:
                    break
                fen = decode_ndd1_to_fen(rec)
                if fen is None:
                    dropped += 1
                    continue
                send(f"position fen {fen}")
                send(go_cmd)
                last_cp: Optional[int] = None
                is_mate = False
                for line in proc.stdout:
                    s = line.strip()
                    if s.startswith("info "):
                        toks = s.split()
                        for i in range(len(toks) - 2):
                            if toks[i] == "score":
                                kind = toks[i + 1]
                                val = toks[i + 2]
                                if kind == "cp":
                                    try:
                                        last_cp = int(val)
                                        is_mate = False
                                    except ValueError:
                                        pass
                                elif kind == "mate":
                                    is_mate = True
                                break
                    elif s.startswith("bestmove"):
                        break

                if is_mate or last_cp is None or abs(last_cp) > max_cp:
                    dropped += 1
                    continue

                out_rec = bytearray(rec)
                struct.pack_into("<h", out_rec, 33, int(last_cp))
                buf.extend(out_rec)
                kept += 1
                if len(buf) >= 64 * 1024:
                    fout.write(buf)
                    buf.clear()
            if buf:
                fout.write(buf)
    finally:
        try:
            send("quit")
            proc.wait(timeout=5)
        except Exception:
            proc.kill()

    return wid, part_path, kept, dropped


def main() -> None:
    ap = argparse.ArgumentParser(description="Relabel NDD1 positions with Stockfish (DAgger)")
    ap.add_argument("--in", dest="inp", required=True, help="Input NDD1 .bin file")
    ap.add_argument("--out", required=True, help="Output Stockfish-relabeled NDD1 .bin file")
    ap.add_argument("--sf", default="stockfish", help="Stockfish binary path")
    ap.add_argument("--nodes", type=int, default=6000, help="Stockfish nodes per position")
    ap.add_argument("--depth", type=int, default=0, help="If >0, use fixed depth instead of nodes")
    ap.add_argument("--hash-mb", type=int, default=16, help="Hash MB per Stockfish worker")
    ap.add_argument("--workers", type=int, default=4, help="Parallel Stockfish processes")
    ap.add_argument("--max-cp", type=int, default=2500, help="Drop positions with |sf_cp| > max_cp or mate")
    ap.add_argument("--max-records", type=int, default=0, help="Optional cap on input records (0=all)")
    args = ap.parse_args()

    with open(args.inp, "rb") as f:
        hdr = f.read(8)
    if len(hdr) < 8 or hdr[:4] != MAGIC:
        raise SystemExit(f"invalid NDD1 input: {args.inp}")
    total_in = struct.unpack("<I", hdr[4:8])[0]
    file_recs = (os.path.getsize(args.inp) - 8) // RECORD_BYTES
    total = min(total_in, file_recs)
    if args.max_records > 0:
        total = min(total, args.max_records)
    if total == 0:
        raise SystemExit("input NDD1 has 0 records")

    workers = max(1, min(args.workers, total))
    chunk = (total + workers - 1) // workers
    tasks = []
    for wid in range(workers):
        s = wid * chunk
        e = min(total, s + chunk)
        if s < e:
            tasks.append((wid, args.inp, s, e, args.sf, args.nodes, args.depth, args.hash_mb, args.max_cp))

    t0 = time.perf_counter()
    print(
        f"sf_relabel_ndd1: relabeling {total:,} positions with {args.sf} "
        f"({'depth=' + str(args.depth) if args.depth > 0 else 'nodes=' + str(args.nodes)}) "
        f"across {len(tasks)} workers...",
        flush=True,
    )
    if len(tasks) == 1:
        results = [_worker_relabel(tasks[0])]
    else:
        with mp.Pool(len(tasks)) as pool:
            results = pool.map(_worker_relabel, tasks)

    results.sort(key=lambda x: x[0])
    total_kept = sum(r[2] for r in results)
    total_dropped = sum(r[3] for r in results)

    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    tmp_out = args.out + ".tmp"
    with open(tmp_out, "wb") as fout:
        fout.write(MAGIC)
        fout.write(struct.pack("<I", total_kept))
        for _, part_path, _, _ in results:
            with open(part_path, "rb") as pin:
                while True:
                    data = pin.read(1 << 20)
                    if not data:
                        break
                    fout.write(data)
            try:
                os.remove(part_path)
            except OSError:
                pass
    os.replace(tmp_out, args.out)

    dt = max(1e-6, time.perf_counter() - t0)
    print(
        f"sf_relabel_ndd1: done in {dt:.1f}s ({total / dt:,.0f} pos/s) | "
        f"kept={total_kept:,} dropped={total_dropped:,} -> {args.out}",
        flush=True,
    )


if __name__ == "__main__":
    main()
