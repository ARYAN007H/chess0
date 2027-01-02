# NNUE Data & Training

Chess0 supports two training pipelines:
1. **`C0NNUE04` (Current — Rust `binpack-feeder` + `train_c0nnue04.py`)**: Streams billion-scale Stockfish `.binpack.zst` corpora (`test80-2024`, `master-binpacks`) or native Rust `NDD1` self-play files directly into PyTorch (`HalfK32` / `HalfK16` / `HalfK8` / `PS` with 8 material output buckets, Dual Virtual Factorizer, AdamW + WSD cosine schedule, 2.6-power WDL loss, Weight EMA, and `torchrun` DDP).
2. **Legacy `C0NNUE01/02/03` (`nnue_train.py`)**: Supports TypeScript/Rust `NDD1`, `.csv`, and `.parquet` datasets for backwards compatibility with `public/nnue-v1.bin`.

## `C0NNUE04` Pipeline (Recommended)

1. **Build the native Rust `.binpack.zst` / `NDD1` feeder (`libchess0_feeder.so`)**:
   ```bash
   cd training/binpack-feeder
   RUSTFLAGS="-D warnings" cargo build --release
   ```
   The feeder decodes `sfbinpack` streams on multiple threads with a lock-free reservoir shuffle, filters noisy tactical positions (in-check, captures, en passant, promotions, `|score| > 2500`, `ply < 16`, `pcs < 4`) while preserving quiet castling moves, and supports clean shutdown via `feeder_stop`.

2. **Train with `training/train_c0nnue04.py` (Single GPU or `torchrun` 2×T4 DDP)**:
   ```bash
   torchrun --nproc_per_node=2 training/train_c0nnue04.py \
     --hf-manifest test80-9b \
     --feeder-lib training/binpack-feeder/target/release/libchess0_feeder.so \
     --scratch-dir /tmp/hf_shards \
     --features halfk32 --h1 416 --buckets 8 --factorizer \
     --batch 16384 --lr 1.5e-3 --lr-min 2e-5 \
     --schedule wsd --warmup-steps 2000 --decay-frac 0.20 \
     --loss-power 2.6 --wdl-lambda 0.75 --weight-decay 0.01 --ema-decay 0.999 \
     --total-positions 9000000000 --superbatch-size 100000000 \
     --reservoir 1048576 --feeder-threads 4 \
     --checkpoint c0nnue04-halfk32-416-10m.pt \
     --out nnue-v4-halfk32-416-10m.bin --parity-check
   ```
   See [KAGGLE_2XT4_GUIDE.md](KAGGLE_2XT4_GUIDE.md) for ready-to-push Kaggle `NvidiaTeslaT4` (GPU T4 ×2) configurations and multi-session `--resume` instructions.

3. **Optional Stage-2 self-play datagen (Native Rust `chess0-cli datagen`)**:
   ```bash
   cargo run --release --manifest-path rust/chess0-rs/Cargo.toml -- \
     datagen --games 50000 --nodes 5000 --threads 4 \
     --nnue nnue-v4-halfk32-416-10m.bin --out data/selfplay.bin
   ```

4. **Verify 0-cp parity across all 5 runtimes**:
   ```bash
   cargo run --release --manifest-path rust/chess0-rs/Cargo.toml -- \
     nnue-parity nnue-v4-halfk32-416-10m.bin
   ```
   `.github/workflows/phase3-c0nnue04-verify.yml` automates 0-cp verification across Python, Native AVX2, 24-ply Finny Table Refresh, WASM SIMD128, and WASM Scalar.

5. **Strength gate & ship to `openchess0.pages.dev`**:
   - Benchmark every candidate net with `fastchess` SPRT (`phase4-search-sprt.yml`) and Stockfish calibration (`sf-elo-calibration.yml`).
   - Copy accepted weights to `public/nnue-v1.bin` (`npx tsx scripts/sync-champion-net.ts <net.bin>`). Cloudflare Pages (`openchess0.pages.dev`) supports up to `25 MiB` per static asset, and `src/engine/cloudCache.ts` caches `.bin` files in browser IndexedDB (`26 MiB` Rust WASM `.bss` cap).

## Current site network

`public/nnue-v1.bin` is currently the `102.6K`-param `C0NNUE02` baseline (`768×64×2 → 32 → 1`, `201 KB`), anchored at **~3035 ± 54 Stockfish 17.1 `UCI_Elo`** (`35–2–3` vs SF-2600, `25–4–11` vs SF-2800, `17–13–10` vs SF-3000, `8–21–11` vs SF-3190). A `10.23M`-param `C0NNUE04` (`HalfK32-416`) network trained on 9B `test80-2024` positions is the next promotion candidate once it passes strength verification.

## Data formats

- **`.binpack.zst`**: Stockfish compressed training data read natively by `sfbinpack` (`training/binpack-feeder`). Scores and WDL outcomes are STM-POV.
- **`NDD1`**: Fixed 36-byte records (`NDD1` magic + u32 little-endian count, 8-byte header) storing STM, packed board, signed centipawn label, and STM WDL outcome. Produced by `chess0-cli datagen` and `scripts/gen-nnue-data.ts`.

## Related files

- [Architecture guide](../ARCHITECTURE.md)
- [Kaggle 2×T4 training guide](KAGGLE_2XT4_GUIDE.md)
- [Project README](../README.md)
- `training/train_c0nnue04.py` — `C0NNUE04` trainer (Dual Factorizer, WSD, EMA, DDP, HF streaming)
- `training/binpack-feeder/` — native Rust `.binpack.zst` / `NDD1` FFI feeder
- `training/kaggle/chess0-c0nnue04-10m-9b/` — Kaggle 2×T4 10.23M 9B training kernel
