#!/usr/bin/env python3
"""
Kaggle 2xT4 torchrun DDP Runner — Chess0 C0NNUE04 HalfK32-256 (6.30M params, default browser net)
on 9B test80-2024 + master-binpacks.

Uses native PyTorch DistributedDataParallel (`torchrun --standalone`) to eliminate DataParallel's
per-step PCIe factorizer broadcast bottleneck while streaming shards straight from Hugging Face
into /kaggle/tmp via the compiled Rust `libchess0_feeder.so` feeder.
"""
import glob
import os
import subprocess
import sys

REPO_URL = "https://github.com/ARYAN007H/chess0.git"
BRANCH = "main"
REPO_DIR = "/kaggle/tmp/chess0"
WORK_DIR = "/kaggle/working"
SCRATCH_DIR = "/kaggle/tmp/hf_shards"


def run(cmd: str, cwd: str | None = None, env: dict | None = None) -> None:
    print(f"\n>>> {cmd}", flush=True)
    subprocess.run(cmd, shell=True, check=True, cwd=cwd, env=env)


def detect_gpu_count() -> int:
    try:
        import torch

        n = torch.cuda.device_count() if torch.cuda.is_available() else 0
        return max(1, n)
    except Exception:
        return 1


def main() -> None:
    os.makedirs(WORK_DIR, exist_ok=True)
    os.makedirs(SCRATCH_DIR, exist_ok=True)

    run("nvidia-smi || true")
    run("lscpu | grep -E 'Model name|CPU\\(s\\)' || true")
    run("df -h /kaggle/tmp /kaggle/working || true")

    # 1. Clone repo on main
    if os.path.exists(REPO_DIR):
        run(f"git fetch origin {BRANCH} && git checkout {BRANCH} && git reset --hard origin/{BRANCH}", cwd=REPO_DIR)
    else:
        run(f"git clone --depth 1 --branch {BRANCH} {REPO_URL} {REPO_DIR}")

    # 2. Ensure Rust toolchain + compile native binpack-feeder cdylib (~25-35s)
    env = os.environ.copy()
    cargo_bin = os.path.expanduser("~/.cargo/bin")
    env["PATH"] = f"{cargo_bin}:{env.get('PATH', '')}"
    if subprocess.run("which cargo", shell=True, env=env).returncode != 0:
        run(
            "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal",
            env=env,
        )

    feeder_dir = os.path.join(REPO_DIR, "training", "binpack-feeder")
    run("cargo build --release", cwd=feeder_dir, env=env)
    feeder_lib = os.path.join(feeder_dir, "target", "release", "libchess0_feeder.so")
    assert os.path.isfile(feeder_lib), f"missing {feeder_lib}"

    # 3. Auto-resume if a prior checkpoint is attached under /kaggle/input
    resume_candidates = sorted(glob.glob("/kaggle/input/**/c0nnue04-halfk32-256-6m*.pt", recursive=True))
    resume_arg = f"--resume {resume_candidates[-1]}" if resume_candidates else ""
    if resume_arg:
        print(f"Auto-resuming from attached checkpoint: {resume_candidates[-1]}", flush=True)

    # 4. Launch 9B streaming training via torchrun DDP (FP16 AMP + Dual Factorizer + WSD + EMA)
    n_gpus = detect_gpu_count()
    train_script = os.path.join(REPO_DIR, "training", "train_c0nnue04.py")
    launcher = (
        f"{sys.executable} -m torch.distributed.run --standalone --nproc_per_node={n_gpus}"
        if n_gpus > 1
        else f"{sys.executable} -u"
    )
    env["PYTHONUNBUFFERED"] = "1"
    env.setdefault("NCCL_DEBUG", "WARN")
    cmd = (
        f"{launcher} {train_script} "
        f"--hf-manifest test80-9b "
        f"--feeder-lib {feeder_lib} "
        f"--scratch-dir {SCRATCH_DIR} "
        f"--features halfk32 --h1 256 --buckets 8 --factorizer "
        f"--batch 16384 --lr 1.5e-3 --lr-min 2e-5 "
        f"--schedule wsd --warmup-steps 2000 --decay-frac 0.20 "
        f"--loss-power 2.6 --wdl-lambda 0.75 --weight-decay 0.001 --ema-decay 0.999 "
        f"--total-positions 9000000000 --superbatch-size 100000000 "
        f"--max-hours 10.5 --reservoir 1048576 --feeder-threads 4 "
        f"{resume_arg} "
        f"--checkpoint {WORK_DIR}/c0nnue04-halfk32-256-6m.pt "
        f"--out {WORK_DIR}/nnue-v4-halfk32-256-6m.bin "
        f"--parity-check"
    )
    run(cmd, cwd=REPO_DIR, env=env)
    run(f"ls -lh {WORK_DIR}")


if __name__ == "__main__":
    main()
