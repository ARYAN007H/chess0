#!/usr/bin/env python3
"""
Kaggle 2xT4 Runner — Chess0 C0NNUE05 HalfK32-416 (10.23M) Dual-Head Eval+Volatility + PSQT Bypass.

Pipeline:
  1. Downloads best available C0NNUE04 10M release net (`nnue-v4-10m-ft` if published, else `nnue-v4-10m-rc1`).
  2. Compiles native AVX2 `chess0-cli` and `libchess0_feeder.so`.
  3. Generates 25,000 on-policy Chess0-10M self-play games (~1.8M quiet NDD2 positions with
     exact `static_eval` + `swing_cp = |deep_cp - static_cp|` targets, O(1) RAM).
  4. Warm-starts C0NNUE05 bit-exactly (or auto-resumes from `/kaggle/input/**/*.pt`) and runs
     zero-sync FP16 AMP `torchrun` 2xT4 DDP on 4.0B positions: 92% unseen `test80-ft` + 8% VRAM-resident NDD2.
"""
import glob
import os
import subprocess
import sys

REPO_OWNER = "ARYAN007H"
REPO_NAME = "chess0"
BRANCH = os.environ.get("CHESS0_BRANCH", "main")
RELEASE_TAG = os.environ.get("CHESS0_NNUE_TAG", "")
ASSET_NAME = os.environ.get("CHESS0_NNUE_ASSET", "")

CANDIDATES = (
    [(RELEASE_TAG, ASSET_NAME or "nnue-v4-halfk32-416-10m.bin")]
    if RELEASE_TAG
    else [
        ("nnue-v4-10m-ft", "nnue-v4-halfk32-416-10m-ft.bin"),
        ("nnue-v4-10m-ft", "nnue-v4-halfk32-416-10m.bin"),
        ("nnue-v4-10m-rc1", "nnue-v4-halfk32-416-10m.bin"),
    ]
)

REPO_URL = f"https://github.com/{REPO_OWNER}/{REPO_NAME}.git"
REPO_DIR = "/kaggle/tmp/chess0"
WORK_DIR = "/kaggle/working"
SCRATCH_DIR = "/kaggle/tmp/hf_shards"
BASE_BIN = "/kaggle/tmp/base-10m.bin"
NDD2_BIN = "/kaggle/tmp/chess0-v5-ndd2.bin"
OUT_BIN = f"{WORK_DIR}/nnue-v5-halfk32-416-10m.bin"


def run(cmd: str, cwd: str | None = None, env: dict | None = None, check: bool = True) -> int:
    print(f"\n>>> {cmd}", flush=True)
    return subprocess.run(cmd, shell=True, check=check, cwd=cwd, env=env).returncode


def detect_gpu_count() -> int:
    try:
        import torch

        n = torch.cuda.device_count() if torch.cuda.is_available() else 0
        return max(1, n)
    except Exception:
        return 1


def download_base_net() -> str:
    last_rc = 1
    for tag, asset in CANDIDATES:
        url = f"https://github.com/{REPO_OWNER}/{REPO_NAME}/releases/download/{tag}/{asset}"
        print(f"trying base net {tag}/{asset}", flush=True)
        last_rc = run(f"curl -fSL --retry 3 --retry-delay 4 -o {BASE_BIN} {url}", check=False)
        if last_rc == 0 and os.path.isfile(BASE_BIN) and os.path.getsize(BASE_BIN) > 1024 * 1024:
            print(f"downloaded base C0NNUE04 net from {tag}/{asset}", flush=True)
            return f"{tag}/{asset}"
    raise SystemExit(f"failed to download base C0NNUE04 net (last curl rc={last_rc})")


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

    download_base_net()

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

    engine_dir = os.path.join(REPO_DIR, "rust", "chess0-rs")
    native_env = env.copy()
    native_env["RUSTFLAGS"] = "-C target-cpu=native"
    run("cargo build --release --bin chess0-cli", cwd=engine_dir, env=native_env)
    chess0_cli = os.path.join(engine_dir, "target", "release", "chess0-cli")
    assert os.path.isfile(chess0_cli), f"missing {chess0_cli}"

    run(
        f"{chess0_cli} datagen --format ndd2 --games 25000 --nodes 6000 --threads 4 "
        f"--opening-plies 8 --nnue {BASE_BIN} --seed 20270101 --out {NDD2_BIN}",
        cwd=REPO_DIR,
        env=env,
    )
    assert os.path.isfile(NDD2_BIN) and os.path.getsize(NDD2_BIN) > 4096, f"missing {NDD2_BIN}"

    resume_candidates = sorted(glob.glob("/kaggle/input/**/c0nnue05-halfk32-416-10m*.pt", recursive=True))
    init_or_resume = (
        f"--resume {resume_candidates[-1]}"
        if resume_candidates
        else f"--init-from-v4-bin {BASE_BIN}"
    )

    n_gpus = detect_gpu_count()
    train_script = os.path.join(REPO_DIR, "training", "train_c0nnue05.py")
    launcher = (
        f"{sys.executable} -m torch.distributed.run --standalone --nproc_per_node={n_gpus}"
        if n_gpus > 1
        else f"{sys.executable} -u"
    )
    env["PYTHONUNBUFFERED"] = "1"
    env.setdefault("NCCL_DEBUG", "WARN")
    cmd = (
        f"{launcher} {train_script} "
        f"--hf-manifest test80-ft "
        f"--ndd2-vol {NDD2_BIN} --vol-mix-ratio 0.08 "
        f"{init_or_resume} "
        f"--feeder-lib {feeder_lib} "
        f"--scratch-dir {SCRATCH_DIR} "
        f"--features halfk32 --h1 416 --buckets 8 "
        f"--batch 16384 --lr 3.0e-4 --lr-min 1.0e-5 "
        f"--schedule cosine --weight-decay 0.001 --vol-weight 0.05 --ema-decay 0.999 "
        f"--total-positions 4000000000 --superbatch-size 100000000 --max-hours 9.8 "
        f"--reservoir 1048576 --feeder-threads 4 "
        f"--checkpoint {WORK_DIR}/c0nnue05-halfk32-416-10m.pt "
        f"--out {OUT_BIN} --parity-check"
    )
    run(cmd, cwd=REPO_DIR, env=env)

    if os.path.isfile(OUT_BIN):
        run(f"{chess0_cli} nnue-parity {OUT_BIN}", cwd=REPO_DIR, env=env)
    run(f"ls -lh {WORK_DIR}")


if __name__ == "__main__":
    main()
