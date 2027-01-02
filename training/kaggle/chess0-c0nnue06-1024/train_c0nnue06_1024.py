#!/usr/bin/env python3
"""
Kaggle 2xT4 Runner — Chess0 C0NNUE06 HalfK32-1024 (25.50M params, SFNNv9-class 3-Layer + PSQT).
Streams 23-shard / 234.47 GiB interleaved Stockfish corpus (`unleashed-234g`) via native AVX2
sharded Rust feeder + zero-copy pinned ring + Tensor Core GEMM + FP16 DDP compression.
"""
import glob
import os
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


def run(cmd: str, cwd: str | None = None, env: dict | None = None) -> None:
    print(f"\n>>> {cmd}", flush=True)
    subprocess.run(cmd, shell=True, check=True, cwd=cwd, env=env)


def detect_gpu_count() -> int:
    try:
        import torch

        return max(1, torch.cuda.device_count() if torch.cuda.is_available() else 1)
    except Exception:
        return 1


def main() -> None:
    os.makedirs(WORK_DIR, exist_ok=True)
    os.makedirs(SCRATCH_DIR, exist_ok=True)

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

    # 2. Auto-resume if prior session checkpoint is attached under /kaggle/input
    resume_candidates = sorted(glob.glob("/kaggle/input/**/c0nnue06-halfk32-1024*.pt", recursive=True))
    resume_arg = f"--resume {resume_candidates[-1]}" if resume_candidates else ""
    if resume_arg:
        print(f"Auto-resuming C0NNUE06-1024 from attached checkpoint: {resume_candidates[-1]}", flush=True)

    # 3. Launch 2xT4 NCCL DDP high-throughput streaming training
    n_gpus = detect_gpu_count()
    train_script = os.path.join(REPO_DIR, "training", "train_c0nnue06.py")
    train_env = env.copy()
    train_env["PYTHONUNBUFFERED"] = "1"
    train_env["OMP_NUM_THREADS"] = "2"

    if n_gpus > 1:
        launcher = f"{sys.executable} -m torch.distributed.run --standalone --nproc_per_node={n_gpus}"
    else:
        launcher = f"{sys.executable} -u"

    # Session 1 target: 25B positions across 234.47 GiB corpus (effective batch = 32768 x 2 = 65536)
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
        f"--total-positions 40000000000 --superbatch-size 100000000 --checkpoint-every 500000000 "
        f"--max-hours 11.0 --reservoir 524288 --feeder-threads 4 "
        f"{resume_arg} "
        f"--checkpoint {CKPT_PT} "
        f"--out {OUT_BIN} "
        f"--parity-check"
    )
    run(cmd, cwd=REPO_DIR, env=train_env)

    # 4. Strict post-train 0-cp Rust parity & 24-ply LAZY_PARITY_OK verification!
    run(f"{chess0_cli} nnue-parity {OUT_BIN}", cwd=REPO_DIR, env=env)
    run(f"ls -lh {WORK_DIR}")


if __name__ == "__main__":
    main()
