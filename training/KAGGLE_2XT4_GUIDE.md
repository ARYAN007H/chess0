# Chess0 — Kaggle 2×T4 `C0NNUE04` Training Playbook

This guide covers training `C0NNUE04` (`HalfK32` + 8 material output buckets + Dual Virtual Factorizer) on Kaggle **GPU T4 ×2** (`"machine_shape": "NvidiaTeslaT4"`) using `training/train_c0nnue04.py` and the compiled Rust `libchess0_feeder.so` streaming feeder.

## 1. Architecture Profiles & Cloudflare Pages Budget

Cloudflare Pages (`openchess0.pages.dev`) serves static assets up to **`25 MiB`** with unlimited bandwidth, and `rust/chess0-rs` allocates a `26 MiB` `.bss` NNUE buffer (cached locally in browser IndexedDB).

| Profile | Flags | Params | Raw `.bin` | Gzip | CI Native AVX2 / WASM SIMD128 |
| --- | --- | ---: | ---: | ---: | --- |
| **Default Browser (`HalfK32-256`)** | `--features halfk32 --h1 256 --buckets 8 --factorizer` | `6.30M` | `12.0 MiB` | `~5.5 MB` | **`3.12 M/s`** / **`2.32 M/s`** |
| **Max Strength (`HalfK32-416`)** | `--features halfk32 --h1 416 --buckets 8 --factorizer` | `10.23M` | `19.5 MiB` | `~9.2 MB` | **`2.75 M/s`** / **`1.97 M/s`** |
| **Ultra-Light (`HalfK8-256`)** | `--features halfk8 --h1 256 --buckets 8 --factorizer` | `1.58M` | `3.0 MiB` | `~1.7 MB` | `3.2M+` / `2.4M+` |

## 2. Launching the 10.23M 9B Kernel (`training/kaggle/chess0-c0nnue04-10m-9b`)

1. Ensure `kernel-metadata.json` includes `"enable_gpu": true`, `"enable_internet": true`, and `"machine_shape": "NvidiaTeslaT4"`.
2. Push via Kaggle CLI:
   ```bash
   kaggle kernels push -p training/kaggle/chess0-c0nnue04-10m-9b
   kaggle kernels status imhumon/chess0-c0nnue04-10m-9b
   ```
3. The kernel clones `main` (or the target branch), installs minimal Rust, builds `libchess0_feeder.so` in ~32s, and streams `test80-2024` `.binpack.zst` shards from Hugging Face with atomic `.part` downloads, multi-pass WSD cosine decay (`1.5e-3 → 2e-5`), float-only Weight EMA (`0.999`), overflow-proof `W1_CLIP = 3.9`, and `--max-hours 10.5` session safety.

## 3. Faster 2×T4 Runs with `torchrun` DDP (Recommended for `6.30M` & Future Runs)

`train_c0nnue04.py` natively supports `DistributedDataParallel` via `torchrun`, eliminating `nn.DataParallel`'s per-step PCIe factorizer broadcast overhead (~311k pos/s → ~750k–1.2M+ pos/s on 2×T4):

```bash
torchrun --nproc_per_node=2 training/train_c0nnue04.py \
  --hf-manifest test80-9b \
  --feeder-lib training/binpack-feeder/target/release/libchess0_feeder.so \
  --scratch-dir /kaggle/tmp/hf_shards \
  --features halfk32 --h1 256 --buckets 8 --factorizer \
  --batch 16384 --lr 1.5e-3 --lr-min 2e-5 \
  --schedule wsd --warmup-steps 2000 --decay-frac 0.20 \
  --loss-power 2.6 --wdl-lambda 0.75 --weight-decay 0.01 --ema-decay 0.999 \
  --total-positions 9000000000 --superbatch-size 100000000 \
  --max-hours 10.5 --reservoir 1048576 --feeder-threads 4 \
  --checkpoint /kaggle/working/c0nnue04-halfk32-256-6m.pt \
  --out /kaggle/working/nnue-v4-halfk32-256-6m.bin --parity-check
```

Rank 0 downloads each shard once (`dist.barrier()` synchronizes ranks), each GPU runs a distinct feeder seed and half-batch, and checkpoints save `model`, `ema`, `opt`, `scaler`, `step`, `positions_seen`, `shard_idx`, and `pass_idx` for seamless multi-session `--resume`.

## 4. Promoting a Trained Net

1. Download `nnue-v4-halfk32-*.bin` from Kaggle output.
2. Verify 0-cp parity with `chess0-cli nnue-parity <net.bin>`.
3. Run a `fastchess` SPRT + Stockfish calibration gauntlet via GitHub Actions before replacing `public/nnue-v1.bin` and deploying to `openchess0.pages.dev`.
