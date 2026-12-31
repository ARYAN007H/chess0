# Chess0 Phase 3 — Kaggle 2×T4 `C0NNUE04` Training Playbook

This guide maximizes Elo per GPU-hour on a Kaggle **GPU T4 ×2** notebook using `training/train_c0nnue04.py` and the native Rust `chess0-cli datagen` binary.

## 1. Architecture Choices & Size Budget

| Profile | Command Flags | Raw `.bin` Size | Gzip Size | Best Use |
| --- | --- | ---: | ---: | --- |
| **Browser Fast (PS 256)** | `--features ps --h1 256 --buckets 8` | `393 KB` | `~210 KB` | Ultra-fast GitHub Pages load, **3M+ NPS** WASM SIMD128 |
| **Browser Strong (HalfK8 256)** | `--features halfk8 --h1 256 --buckets 8` | `3.15 MB` | `~1.7 MB` | Sweet spot: strong king-safety eval + **2.5–3.0M NPS** WASM |
| **Research Heavy (HalfK8 512)** | `--features halfk8 --h1 512 --buckets 8` | `6.30 MB` | `~3.4 MB` | Maximum Elo for native/paper benchmarks |

## 2. Two-Stage Training Recipe (Best Elo within 20h T4×2)

### Stage A — Pretrain on Lichess Evaluations (10M–30M positions, ~2–4 hours on 2×T4)
Using your existing `--predecoded` Kaggle datasets (or Lichess Parquet directly):
```bash
python3 training/train_c0nnue04.py \
  --predecoded /kaggle/input/your-shard-0,/kaggle/input/your-shard-1 \
  --features halfk8 --h1 256 --buckets 8 \
  --epochs 30 --batch 32768 --lr 1e-3 --lr-min 2e-5 \
  --checkpoint /kaggle/working/c0nnue04_pretrain.pt \
  --out /kaggle/working/c0nnue04_pretrain.bin \
  --parity-check
```
*Note: With `nn.EmbeddingBag` + FP16 AMP + `DataParallel` on 2×T4, batch `32768` runs at **1.5M–3M+ pos/s** (~10–20s per epoch for 20M positions).*

### Stage B — Rust Self-Play Datagen + WDL-Blended Fine-Tune (Highest Elo Jump)
1. Generate 2M–5M clean quiet positions with Rust `chess0-cli datagen` (zero Python/TS overhead):
   ```bash
   ./chess0-cli datagen \
     --games 50000 --nodes 5000 --threads 4 \
     --nnue c0nnue04_pretrain.bin \
     --out /kaggle/working/selfplay-5m.bin
   ```
2. Fine-tune from Stage A checkpoint with WDL blending (`--wdl-lambda 0.70` = 70% search eval + 30% game outcome):
   ```bash
   python3 training/train_c0nnue04.py \
     --data /kaggle/working/selfplay-5m.bin \
     --resume /kaggle/working/c0nnue04_pretrain.pt \
     --features halfk8 --h1 256 --buckets 8 \
     --epochs 15 --batch 16384 --lr 2e-4 --lr-min 5e-6 \
     --wdl-lambda 0.70 \
     --checkpoint /kaggle/working/c0nnue04_ft.pt \
     --out /kaggle/working/nnue-v4-halfk8-256.bin \
     --parity-check
   ```

## 3. Verifying & Shipping Your Trained Net
1. Download `nnue-v4-halfk8-256.bin` (or `nnue-v4-ps-256.bin`).
2. Run a `fastchess` SPRT via GitHub Actions comparing the new `C0NNUE04` net against `public/nnue-v1.bin` before promoting it to `public/`.
