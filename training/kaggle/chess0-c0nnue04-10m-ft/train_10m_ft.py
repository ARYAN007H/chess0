#!/usr/bin/env python3
"""
Kaggle 2xT4 Runner — Chess0 C0NNUE04 HalfK32-416 (10.23M) Gen-2 Fine-Tune + On-Policy DAgger.

Pipeline:
  1. Downloads proven ~3240 base binary from GitHub Release `nnue-v4-10m-rc1` (SHA256 verified).
  2. Compiles native AVX2 `chess0-cli` and `libchess0_feeder.so`.
  3. Generates 10,000 on-policy Chess0-10M self-play games (6k nodes/move) via O(1)-RAM streaming
     datagen, and relabels them with Stockfish (5k nodes) while preserving Chess0 game WDL outcomes.
  4. Runs zero-CUDA-sync `torchrun` 2xT4 DDP fine-tuning initialized bit-exactly via `--init-from-bin`
     (`--no-factorizer`, `int16` pinned H2D, fused AdamW, `_foreach_` EMA, `weight_decay=0.001`) on
     5.0B positions: 80% unseen `test80-ft` (Jun + fishpack32 first) / 20% live DAgger mix.
"""
import glob
import hashlib
import os
import shutil
import subprocess
import sys

REPO_OWNER = "ARYAN007H"
REPO_NAME = "chess0"
BRANCH = "main"
RELEASE_TAG = "nnue-v4-10m-rc1"
ASSET_NAME = "nnue-v4-halfk32-416-10m.bin"
BASE_BIN_SHA256 = "31f12e2e96055e518904dd1b59c44f2994f20f3718a7035cf5312760e17eddc5"

REPO_URL = f"https://github.com/{REPO_OWNER}/{REPO_NAME}.git"
BASE_BIN_URL = f"https://github.com/{REPO_OWNER}/{REPO_NAME}/releases/download/{RELEASE_TAG}/{ASSET_NAME}"

REPO_DIR = "/kaggle/tmp/chess0"
WORK_DIR = "/kaggle/working"
SCRATCH_DIR = "/kaggle/tmp/hf_shards"
BASE_BIN = "/kaggle/tmp/base-10m.bin"
SELFPLAY_BIN = "/kaggle/tmp/chess0-10m-sp.bin"
DAGGER_BIN = "/kaggle/tmp/chess0-10m-dagger.bin"


def run(cmd: str, cwd: str | None = None, env: dict | None = None, check: bool = True) -> int:
    print(f"\n>>> {cmd}", flush=True)
    return subprocess.run(cmd, shell=True, check=check, cwd=cwd, env=env).returncode


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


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

    # 2. Download & verify base 10.23M release binary
    run(f"curl -fSL --retry 5 --retry-delay 5 -o {BASE_BIN} {BASE_BIN_URL}")
    got_sha = sha256_file(BASE_BIN)
    assert got_sha == BASE_BIN_SHA256, f"SHA256 mismatch: {got_sha} != {BASE_BIN_SHA256}"
    print(f"Verified base 10M binary SHA256={got_sha}", flush=True)

    # 3. Install minimal Rust & build native AVX2 chess0-cli + libchess0_feeder.so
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

    # 4. Stage A: Generate 10,000 on-policy Chess0-10M self-play games (~450k quiet positions)
    run(
        f"{chess0_cli} datagen --games 10000 --nodes 6000 --threads 4 --opening-plies 8 "
        f"--nnue {BASE_BIN} --seed 20270101 --out {SELFPLAY_BIN}",
        cwd=REPO_DIR,
        env=env,
    )

    # Optional Stockfish DAgger relabeling (falls back cleanly to pure Chess0 self-play if unavailable)
    mix_bin = SELFPLAY_BIN
    sf_path = shutil.which("stockfish")
    if not sf_path:
        run("apt-get update -qq && apt-get install -y -qq stockfish", check=False)
        sf_path = shutil.which("stockfish") or ("/usr/games/stockfish" if os.path.isfile("/usr/games/stockfish") else None)
    if sf_path:
        relabel_script = os.path.join(REPO_DIR, "training", "sf_relabel_ndd1.py")
        rc = run(
            f"{sys.executable} -u {relabel_script} --in {SELFPLAY_BIN} --out {DAGGER_BIN} "
            f"--sf {sf_path} --nodes 5000 --workers 4 --hash-mb 16",
            cwd=REPO_DIR,
            env=env,
            check=False,
        )
        if rc == 0 and os.path.isfile(DAGGER_BIN) and os.path.getsize(DAGGER_BIN) > 4096:
            mix_bin = DAGGER_BIN
            print(f"Using Stockfish-relabeled DAgger corpus: {mix_bin}", flush=True)
        else:
            print("Relabel skipped/failed; falling back to pure Chess0 self-play corpus.", flush=True)
    else:
        print("Stockfish binary unavailable; using pure Chess0 self-play corpus.", flush=True)

    # 5. Auto-resume if a prior fine-tune checkpoint is attached under /kaggle/input
    resume_candidates = sorted(glob.glob("/kaggle/input/**/c0nnue04-halfk32-416-10m-ft*.pt", recursive=True))
    init_or_resume = (
        f"--resume {resume_candidates[-1]}"
        if resume_candidates
        else f"--init-from-bin {BASE_BIN}"
    )

    # 6. Stage B: Ultra-fast torchrun 2xT4 DDP fine-tune (5.0B positions, 80% unseen test80-ft + 20% DAgger)
    n_gpus = detect_gpu_count()
    train_script = os.path.join(REPO_DIR, "training", "train_c0nnue04.py")
    launcher = (
        f"{sys.executable} -m torch.distributed.run --standalone --nproc_per_node={n_gpus}"
        if n_gpus > 1
        else f"{sys.executable} -u"
    )
    env["PYTHONUNBUFFERED"] = "1"
    env.setdefault("NCCL_DEBUG", "WARN")
    out_bin = f"{WORK_DIR}/nnue-v4-halfk32-416-10m-ft.bin"
    cmd = (
        f"{launcher} {train_script} "
        f"--hf-manifest test80-ft "
        f"--mix-local {mix_bin} --mix-ratio 0.20 "
        f"--feeder-lib {feeder_lib} "
        f"--scratch-dir {SCRATCH_DIR} "
        f"--features halfk32 --h1 416 --buckets 8 --no-factorizer "
        f"--batch 16384 --lr 3.5e-4 --lr-min 1.0e-5 "
        f"--schedule cosine --loss-power 2.6 --wdl-lambda 0.70 "
        f"--weight-decay 0.001 --ema-decay 0.999 "
        f"--total-positions 5000000000 --superbatch-size 100000000 "
        f"--max-hours 9.8 --reservoir 1048576 --feeder-threads 4 "
        f"{init_or_resume} "
        f"--checkpoint {WORK_DIR}/c0nnue04-halfk32-416-10m-ft.pt "
        f"--out {out_bin} "
        f"--parity-check"
    )
    run(cmd, cwd=REPO_DIR, env=env)

    # 7. Native 24-ply Finny parity check on final exported weights
    if os.path.isfile(out_bin):
        run(f"{chess0_cli} nnue-parity {out_bin}", cwd=REPO_DIR, env=env)
    run(f"ls -lh {WORK_DIR}")


if __name__ == "__main__":
    main()
