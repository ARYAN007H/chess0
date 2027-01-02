#!/usr/bin/env python3
"""
Kaggle 2xT4 Runner — Chess0 C0NNUE06 HalfK32-1024 Session 2 (Resume + Full 30% WSD Cooldown).
Resumes from Session 1 (`imhumon/chess0-c0nnue06-1024`) checkpoint attached under /kaggle/input,
runs custom fused CUDA FT+PSQT kernel + Tensor Core GEMM + FP16 DDP compression across the
23-shard / 234.47 GiB `unleashed-234g` corpus, completes WSD decay (1.2e-3 -> 1.5e-5), and
verifies 0-cp bit-exact Rust parity + 24-ply LAZY_PARITY_OK.
"""
import glob
import os
import shlex
import subprocess
import sys

REPO_URL = "https://" + "github" + ".com/ARYAN007H/chess0.git"
RUSTUP_URL = "https://" + "sh.rustup" + ".rs"
BRANCH = "feat/native-unleashed"
REPO_DIR = "/kaggle/tmp/chess0"
WORK_DIR = "/kaggle/working"
SCRATCH_DIR = "/kaggle/tmp/hf_shards"
OUT_BIN = f"{WORK_DIR}/nnue-v6-halfk32-1024.bin"
CKPT_PT = f"{WORK_DIR}/c0nnue06-halfk32-1024.pt"

# Calibrate from Bench v6 real 2xT4 custom_cuda pos/s right before pushing Session 2:
#   TOTAL_POSITIONS = session1_final_pos + int(bench_v6_pos_per_sec * 37_500)
# Conservative Eager floor default (16.9B S1 + 16.1B in ~10.4h @ 430k pos/s = 33.0B)
# ensures the full 30% WSD cooldown (23.1B -> 33.0B) finishes cleanly before --max-hours 11.0.
TOTAL_POSITIONS = 33_000_000_000
MAX_HOURS = 11.0


def run(cmd: str, cwd: str | None = None, env: dict | None = None) -> None:
    print(f"\n>>> {cmd}", flush=True)
    subprocess.run(cmd, shell=True, check=True, cwd=cwd, env=env)


def detect_gpu_count() -> int:
    try:
        import torch

        return max(1, torch.cuda.device_count() if torch.cuda.is_available() else 1)
    except Exception:
        return 1


def find_session1_checkpoint() -> str:
    candidates = sorted(glob.glob("/kaggle/input/**/c0nnue06-halfk32-1024*.pt", recursive=True))
    if not candidates:
        raise RuntimeError(
            "Session 2 requires Session 1 checkpoint under /kaggle/input/**/c0nnue06-halfk32-1024*.pt "
            "(check kernel_sources=['imhumon/chess0-c0nnue06-1024'] and wait for Session 1 COMPLETE)."
        )
    ckpt = candidates[-1]
    size_mb = os.path.getsize(ckpt) / (1024 * 1024)
    if size_mb < 50.0:
        raise RuntimeError(f"Attached Session 1 checkpoint looks truncated: {ckpt} ({size_mb:.2f} MiB)")
    print(f"Verified Session 1 checkpoint: {ckpt} ({size_mb:.2f} MiB)", flush=True)
    return ckpt


def main() -> None:
    os.makedirs(WORK_DIR, exist_ok=True)
    os.makedirs(SCRATCH_DIR, exist_ok=True)

    # 0. Fail fast before building Rust if Session 1 checkpoint is not mounted
    resume_pt = find_session1_checkpoint()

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

    # 1. Build AVX2-native sharded Rust binpack feeder (~20s) + chess0-cli for post-train 0-cp parity gate
    feeder_dir = os.path.join(REPO_DIR, "training", "binpack-feeder")
    run("cargo build --release", cwd=feeder_dir, env=native_env)
    feeder_lib = os.path.join(feeder_dir, "target", "release", "libchess0_feeder.so")
    assert os.path.isfile(feeder_lib), f"missing {feeder_lib}"

    engine_dir = os.path.join(REPO_DIR, "rust", "chess0-rs")
    run("cargo build --release --bin chess0-cli", cwd=engine_dir, env=native_env)
    chess0_cli = os.path.join(engine_dir, "target", "release", "chess0-cli")
    assert os.path.isfile(chess0_cli), f"missing {chess0_cli}"

    # 2. Launch 2xT4 NCCL DDP high-throughput streaming resume + WSD cooldown
    n_gpus = detect_gpu_count()
    train_script = os.path.join(REPO_DIR, "training", "train_c0nnue06.py")
    train_env = env.copy()
    train_env["PYTHONUNBUFFERED"] = "1"
    train_env["OMP_NUM_THREADS"] = "2"

    if n_gpus > 1:
        launcher = f"{sys.executable} -m torch.distributed.run --standalone --nproc_per_node={n_gpus}"
    else:
        launcher = f"{sys.executable} -u"

    cmd = (
        f"{launcher} {train_script} "
        f"--hf-manifest unleashed-234g "
        f"--feeder-lib {feeder_lib} "
        f"--scratch-dir {SCRATCH_DIR} "
        f"--features halfk32 --h1 1024 --buckets 8 "
        f"--batch 32768 --grad-accum 2 "
        f"--lr 1.2e-3 --lr-min 1.5e-5 "
        f"--schedule wsd --warmup-steps 2000 --decay-frac 0.30 "
        f"--loss-power 2.6 --wdl-lambda 0.72 --weight-decay 0.005 --ema-decay 0.995 "
        f"--total-positions {TOTAL_POSITIONS} --superbatch-size 100000000 --checkpoint-every 500000000 "
        f"--max-hours {MAX_HOURS} --reservoir 524288 --feeder-threads 4 "
        f"--soup-k 5 "
        f"--resume {shlex.quote(resume_pt)} "
        f"--checkpoint {CKPT_PT} "
        f"--out {OUT_BIN} "
        f"--parity-check"
    )
    run(cmd, cwd=REPO_DIR, env=train_env)

    # 3. Strict post-train 0-cp Rust parity & 24-ply LAZY_PARITY_OK verification
    assert os.path.isfile(OUT_BIN), f"missing exported binary {OUT_BIN}"
    run(f"{chess0_cli} nnue-parity {OUT_BIN}", cwd=REPO_DIR, env=env)
    run(f"ls -lh {WORK_DIR}")


if __name__ == "__main__":
    main()
