#!/usr/bin/env python3
"""
3-Minute Real Kaggle 2xT4 Hardware Proof & Throughput Ceiling Benchmark for C0NNUE06 HalfK32-1024:
  1. Compiles custom CUDA kernel `c0nnue06_ft_cuda.cu` + asserts forward & ALL backward grads match PyTorch.
  2. Exports folded Virtual Factorizer `C0NNUE06-1024` net & asserts 5/5 FENs 0-cp exact PY==Rust + LAZY_PARITY_OK.
  3. Benchmarks 1xT4 PyTorch Eager vs 1xT4 Custom CUDA FT (synthetic pinned batch, proves exact GPU ceiling).
  4. Benchmarks real Rust sharded binpack-feeder (`fishpack32.binpack` first 128 MiB) on Kaggle's 4 vCPUs.
  5. Runs real 2xT4 NCCL DDP end-to-end streaming + checkpoint save/resume + clean shard EOF (zero deadlock).
"""
import os
import re
import subprocess
import sys
import time

REPO_URL = "https://" + "github" + ".com/ARYAN007H/chess0.git"
RUSTUP_URL = "https://" + "sh.rustup" + ".rs"
FISHPACK_URL = "https://" + "huggingface" + ".co/datasets/official-stockfish/master-binpacks/resolve/main/fishpack32.binpack"
BRANCH = "feat/native-unleashed"
REPO_DIR = "/kaggle/tmp/chess0"
BENCH_BINPACK = "/kaggle/tmp/fishpack32_head.binpack"


def run(cmd: str, cwd: str | None = None, env: dict | None = None) -> str:
    print(f"\n>>> {cmd}", flush=True)
    res = subprocess.run(cmd, shell=True, check=True, cwd=cwd, env=env, text=True, capture_output=True)
    if res.stdout:
        print(res.stdout, flush=True)
    if res.stderr:
        print(res.stderr, flush=True)
    return res.stdout


def main() -> None:
    run("nvidia-smi || true")
    run("lscpu | grep -E 'Model name|CPU\\(s\\)' || true")
    run("df -h /kaggle/tmp /kaggle/working || true")

    if os.path.exists(REPO_DIR):
        run(f"git fetch origin {BRANCH} && git checkout {BRANCH} && git reset --hard origin/{BRANCH}", cwd=REPO_DIR)
    else:
        run(f"git clone --depth 1 --branch {BRANCH} {REPO_URL} {REPO_DIR}")

    env = os.environ.copy()
    cargo_bin = os.path.expanduser("~/.cargo/bin")
    env["PATH"] = f"{cargo_bin}:{env.get('PATH', '')}"
    if subprocess.run("which cargo", shell=True, env=env).returncode != 0:
        run(f"curl --proto '=https' --tlsv1.2 -sSf {RUSTUP_URL} | sh -s -- -y --profile minimal", env=env)

    native_env = env.copy()
    native_env["RUSTFLAGS"] = "-C target-cpu=native"

    feeder_dir = os.path.join(REPO_DIR, "training", "binpack-feeder")
    run("cargo build --release", cwd=feeder_dir, env=native_env)
    feeder_lib = os.path.join(feeder_dir, "target", "release", "libchess0_feeder.so")

    engine_dir = os.path.join(REPO_DIR, "rust", "chess0-rs")
    run("cargo build --release --bin chess0-cli", cwd=engine_dir, env=native_env)
    chess0_cli = os.path.join(engine_dir, "target", "release", "chess0-cli")

    sys.path.insert(0, os.path.join(REPO_DIR, "training"))
    import numpy as np
    import torch
    import train_c0nnue06 as t6

    # ------------------------------------------------------------------
    # PROOF 1: Folded Virtual Factorizer 0-cp exact Python <-> Rust Parity
    # ------------------------------------------------------------------
    smoke_bin = "/kaggle/tmp/smoke_v6_1024_fact.bin"
    py_out = run(
        f"{sys.executable} -u {REPO_DIR}/training/train_c0nnue06.py "
        f"--features halfk32 --h1 1024 --buckets 8 --smoke-export {smoke_bin}",
        cwd=REPO_DIR,
        env=env,
    )
    rs_out = run(f"{chess0_cli} nnue-parity {smoke_bin}", cwd=REPO_DIR, env=env)
    assert "LAZY_PARITY_OK" in rs_out, "Missing LAZY_PARITY_OK!"
    py_vals = [int(m.group(1)) for m in re.finditer(r"^PY_PARITY\s+(-?\d+)\s+\|", py_out, re.M)]
    rs_vals = [int(m.group(1)) for m in re.finditer(r"^PARITY\s+(-?\d+)\s+\|", rs_out, re.M)]
    assert len(py_vals) == 5 and py_vals == rs_vals, f"PARITY MISMATCH: py={py_vals} rs={rs_vals}"
    print(f"PROOF 1 PASS [Folded Factorizer 0-cp Exact]: py==rust=={py_vals} + LAZY_PARITY_OK", flush=True)

    # ------------------------------------------------------------------
    # PROOF 2 & 3: Custom CUDA Kernel Self-Test + 1xT4 Eager vs CUDA Speed
    # ------------------------------------------------------------------
    dev = torch.device("cuda:0")
    ext = t6.load_c0nnue06_cuda_ext("/kaggle/tmp/bench_cuda_ext")
    assert ext is not None, "CUDA extension failed to compile on Kaggle T4!"
    assert t6.verify_cuda_kernel(ext, dev, h1=1024), "CUDA kernel gradient self-test failed!"

    def bench_gpu(use_cuda_kern: bool, bsz: int = 16384, accum: int = 2, steps: int = 30) -> float:
        m = t6.C0NNUE06(inp=24576, h1=1024, buckets=8, use_psqt=True, use_factorizer=True, use_cuda_kernel=use_cuda_kern).to(dev)
        torch.cuda.reset_peak_memory_stats(dev)
        if use_cuda_kern:
            m.attach_cuda_ext(ext)
        opt = torch.optim.AdamW(t6.adamw_param_groups_v6(m, 0.005), lr=1.2e-3, fused=True)
        scaler = torch.amp.GradScaler("cuda", init_scale=512.0, growth_interval=2000)
        idx_us = torch.full((bsz, 32), 24576, dtype=torch.int16, device=dev)
        idx_th = torch.full((bsz, 32), 24576, dtype=torch.int16, device=dev)
        # Realistic ~20 active pieces/pos
        idx_us[:, :20] = torch.randint(0, 24576, (bsz, 20), dtype=torch.int16, device=dev)
        idx_th[:, :20] = torch.randint(0, 24576, (bsz, 20), dtype=torch.int16, device=dev)
        bkt = torch.randint(0, 8, (bsz,), dtype=torch.uint8, device=dev)
        yb = torch.randn((bsz,), device=dev) * 200.0
        wb = torch.full((bsz,), 0.5, device=dev)

        # Warmup
        for _ in range(5):
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                p = torch.sigmoid(m(idx_us, idx_th, bkt).float() / 400.0)
                loss = torch.mean(torch.abs(p - wb).pow(2.6))
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        torch.cuda.synchronize()

        t0 = time.perf_counter()
        for s in range(steps):
            opt.zero_grad(set_to_none=True)
            for _ in range(accum):
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    p = torch.sigmoid(m(idx_us, idx_th, bkt).float() / 400.0)
                    t = 0.72 * torch.sigmoid(yb / 400.0) + 0.28 * wb
                    loss = torch.mean(torch.abs(p - t).pow(2.6))
                scaler.scale(loss / accum).backward()
            scaler.step(opt)
            scaler.update()
            if (s & 15) == 15:
                m.clamp_weights_()
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        pos_per_s = (bsz * accum * steps) / dt
        mem_gb = torch.cuda.max_memory_allocated(dev) / (1024**3)
        print(
            f"PROOF 3 [{'CUDA_FUSED' if use_cuda_kern else 'PYTORCH_EAGER'} 1xT4]: "
            f"{pos_per_s:,.0f} pos/s (2xT4 est: {pos_per_s*1.9:,.0f} pos/s) | peak_vram={mem_gb:.2f} GiB",
            flush=True,
        )
        return pos_per_s

    eager_sps = bench_gpu(False)
    cuda_sps = bench_gpu(True)
    print(f"GPU_SPEEDUP: {cuda_sps / max(1.0, eager_sps):.2f}x faster with custom CUDA FT!", flush=True)

    # ------------------------------------------------------------------
    # PROOF 4: Real Rust Sharded Feeder Speed on Kaggle's 4 vCPUs
    # ------------------------------------------------------------------
    # Download a ~260 MiB prefix of fishpack32.binpack, trim cleanly to last BINP chunk boundary!
    run(f"curl -sSL -r 0-268435455 -o {BENCH_BINPACK}.raw {FISHPACK_URL}")
    raw = open(BENCH_BINPACK + ".raw", "rb").read()
    off = 0
    last_good = 0
    while off + 8 <= len(raw) and raw[off : off + 4] == b"BINP":
        ln = int.from_bytes(raw[off + 4 : off + 8], "little")
        if off + 8 + ln > len(raw):
            break
        off += 8 + ln
        last_good = off
    with open(BENCH_BINPACK, "wb") as f:
        f.write(raw[:last_good])
    os.remove(BENCH_BINPACK + ".raw")
    print(f"Prepared clean real binpack slice: {last_good / (1024**2):.1f} MiB", flush=True)

    fl = t6.ShardedFeederLib(feeder_lib)
    ptr = fl.create([BENCH_BINPACK], 32, 8, 4, 262144, 42, rank=0, world_size=1)
    fu = np.empty((16384, 32), dtype=np.uint16)
    ft = np.empty((16384, 32), dtype=np.uint16)
    ob = np.empty(16384, dtype=np.uint8)
    cp = np.empty(16384, dtype=np.int16)
    wdl = np.empty(16384, dtype=np.uint8)
    t0 = time.perf_counter()
    tot = 0
    while tot < 2_500_000:
        n = fl.next_batch(ptr, 16384, fu, ft, ob, cp, wdl)
        if n <= 0:
            break
        tot += n
    dt = time.perf_counter() - t0
    raw_p, kept_p = fl.stats(ptr)
    fl.destroy(ptr)
    print(
        f"PROOF 4 [Rust Feeder 4-vCPU Real Binpack]: {tot / dt:,.0f} kept pos/s "
        f"(raw={raw_p:,}, kept={kept_p:,}, keep_rate={100.0 * kept_p / max(1, raw_p):.1f}%)",
        flush=True,
    )

    # ------------------------------------------------------------------
    # PROOF 5: Real End-to-End 2xT4 NCCL DDP + Clean Shard EOF + Save/Resume
    # ------------------------------------------------------------------
    n_gpus = max(1, torch.cuda.device_count())
    launcher = (
        f"{sys.executable} -m torch.distributed.run --standalone --nproc_per_node={n_gpus}"
        if n_gpus > 1
        else f"{sys.executable} -u"
    )
    ckpt = "/kaggle/tmp/bench_ckpt.pt"
    out_bin = "/kaggle/tmp/bench_out.bin"
    run(
        f"{launcher} {REPO_DIR}/training/train_c0nnue06.py "
        f"--binpack {BENCH_BINPACK} --feeder-lib {feeder_lib} "
        f"--scratch-dir /kaggle/tmp --features halfk32 --h1 1024 --buckets 8 "
        f"--batch 32768 --grad-accum 2 --reservoir 262144 --feeder-threads 4 "
        f"--superbatch-size 4000000 --total-positions 10000000 "
        f"--checkpoint {ckpt} --out {out_bin} --parity-check",
        cwd=REPO_DIR,
        env=env,
    )
    # Verify resume works cleanly without deadlock!
    py_final = run(
        f"{launcher} {REPO_DIR}/training/train_c0nnue06.py "
        f"--binpack {BENCH_BINPACK} --feeder-lib {feeder_lib} "
        f"--scratch-dir /kaggle/tmp --features halfk32 --h1 1024 --buckets 8 "
        f"--batch 32768 --grad-accum 2 --reservoir 262144 --feeder-threads 4 "
        f"--superbatch-size 2000000 --total-positions 12000000 "
        f"--resume {ckpt} --checkpoint {ckpt} --out {out_bin} --parity-check",
        cwd=REPO_DIR,
        env=env,
    )
    rs_final = run(f"{chess0_cli} nnue-parity {out_bin}", cwd=REPO_DIR, env=env)
    assert "LAZY_PARITY_OK" in rs_final
    py_vals_final = [int(m.group(1)) for m in re.finditer(r"^PY_PARITY\s+(-?\d+)\s+\|", py_final, re.M)]
    rs_vals_final = [int(m.group(1)) for m in re.finditer(r"^PARITY\s+(-?\d+)\s+\|", rs_final, re.M)]
    assert len(py_vals_final) == 5 and py_vals_final == rs_vals_final, f"FINAL PARITY MISMATCH: py={py_vals_final} rs={rs_vals_final}"
    print("PROOF 5 PASS [2xT4 DDP E2E + Clean EOF + Resume + Post-Train Rust 0-cp Parity]: ALL GREEN!", flush=True)


if __name__ == "__main__":
    main()
