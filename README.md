# Chess0

Chess0 is a from-scratch chess engine, NNUE training pipeline, and local-first browser workbench. The primary playing engine (`rust/chess0-rs`) is `#![no_std]` Rust compiled to both native AVX2/Lazy-SMP binaries and WebAssembly (`simd128` + scalar fallback), running inside Web Workers with `SharedArrayBuffer` instant-abort and quantized NNUE evaluation.

[Play Chess0](https://openchess0.pages.dev/) · [Architecture](ARCHITECTURE.md) · [Training](training/README.md) · [Kaggle 2×T4 Guide](training/KAGGLE_2XT4_GUIDE.md) · [Contributing](CONTRIBUTING.md)

![Chess0 playing itself](docs/hero.gif)

## Highlights

- **Rust WASM SIMD128 + Native AVX2 engine (`rust/chess0-rs`)**: Bitboard move generation, lockless 4-way 64-bit XOR-keyed `AtomicU64` transposition table (32 MiB `.bss`), lazy incremental `i16` SIMD NNUE with 64-slot Finny Tables, and Phase 4 search (5-table + continuation correction history, capture-history LMR/malus, pawn-threat ordering/LMR, singular/double/negative extensions, ProbCut, IIR).
- **Multi-threaded search**: Native UCI Lazy SMP (`Threads` 1–64, async `stop`, `go infinite`, `MoveOverhead`) and browser multi-worker pool with `SharedArrayBuffer` `<1 ms` abort powered by native `COOP`/`COEP` headers on Cloudflare Pages.
- **Instant caching**: IndexedDB persistence for NNUE binaries (`26 MiB` capacity), plus CORS-safe Lichess Cloud Eval and 7-man Syzygy Tablebase probing with automatic offline fallback to local Rust WASM.
- **Precision Studio workbench (`src/`)**: Play vs Bot (Coach Assisted & Competitive Elo), online invite-link or local PvP, tactical puzzles, interactive lessons, 3-line Multi-PV analysis, Game Review, and Opening Explorer in Obsidian Studio (dark) and Archival Paper (light) themes.
- **High-throughput NNUE training (`training/`)**: Rust `sfbinpack` `.zst` streaming feeder (`libchess0_feeder.so`), Dual Virtual Factorizer (`HalfK32 + HalfK8 + PS`), AdamW + WSD cosine schedule, 2.6-power WDL loss, Weight EMA, and `torchrun` DDP support.

## Current engine & measured benchmarks

| Area | Implementation |
| --- | --- |
| Primary engine | `rust/chess0-rs` (`#![no_std]` core + native `chess0-cli` + `chess0-simd128.wasm` / `chess0-scalar.wasm`) |
| Reference engine | `src/engine/` pure TypeScript (UI legality/SAN facade, v1/v2 modes, fallback) |
| Transposition table | 32 MiB lockless 4-way 64-bit XOR-keyed atomic table (`SHARED_TT`, 0 bytes in `.wasm`) |
| Active site network | `public/nnue-v1.bin` (`C0NNUE02`, `768×64×2 → 32 → 1`, 102.6K params, 201 KB) |
| Next-gen format | `C0NNUE04` (`HalfK32` `24576→416×2→8` 10.23M & `24576→256×2→8` 6.30M, 0-cp bit-exact Python/AVX2/Finny/WASM parity) |
| Live host | Cloudflare Pages project `openchess0` at [openchess0.pages.dev](https://openchess0.pages.dev/) (`COOP: same-origin`, `COEP: require-corp`) |

### Measured strength & speed (GitHub Actions runners)

- **Stockfish 17.1 `UCI_Elo` calibration** (`5+0.05`, 1t, 32 MB hash, `8moves_v3`, legacy `102.6K` `public/nnue-v1.bin`):
  - vs `SF-2600`: **35–2–3** (`91.25%`, `+407 ± 214`)
  - vs `SF-2800`: **25–4–11** (`76.25%`, `+203 ± 102`)
  - vs `SF-3000`: **17–13–10** (`55.00%`, `+35 ± 88`)
  - vs `SF-3190`: **8–21–11** (`33.75%`, `-117 ± 102`)
  - Inverse-variance anchored baseline: **~3035 ± 54 Stockfish `UCI_Elo`**.
- **Phase 4 search upgrades vs `main`** (600 games at `5+0.05` on identical `public/nnue-v1.bin`): **139–116–345** (`51.92%`, **+13.3 Elo**).
- **CI single-thread speed** (lockless atomic TT + Finny Tables):
  - Native AVX2 `d=12`: `2.63 M/s` (`102.6K`), `3.12 M/s` (`HalfK32-256`, 6.30M), `2.75 M/s` (`HalfK32-416`, 10.23M).
  - Browser WASM SIMD128 `d=10`: `2.32 M/s` (`HalfK32-256`), `1.97 M/s` (`HalfK32-416`); binary size `86 KB` gzip (`289 KB` raw).

## Get started

Requirements: Node.js 18+ or Bun (plus Rust stable + `wasm32-unknown-unknown` + `binaryen` if rebuilding WASM locally).

```bash
bun install
bun run dev
```

Main checks:

```bash
bun run test
bun run perft:quick
bun run build
```

| Command | Purpose |
| --- | --- |
| `bun run perft` | Full TypeScript move-generation perft suite |
| `bun run bench` | Search benchmark |
| `cargo run --release --manifest-path rust/chess0-rs/Cargo.toml -- uci` | Native Rust UCI engine (`Threads`, `MoveOverhead`, `Hash`, `EvalFile`) |
| `cargo run --release --manifest-path rust/chess0-rs/Cargo.toml -- bench` | Native Rust search benchmark |
| `wrangler pages deploy dist --project-name=openchess0 --branch=main` | Deploy built Cloudflare Pages bundle (`--base=/`) |

GitHub Actions verifies typecheck, unit tests, puzzle suite, Rust `C0NNUE04` 0-cp parity, and builds the Cloudflare Pages artifact (`cloudflare-build.yml`). Production is hosted at [openchess0.pages.dev](https://openchess0.pages.dev/).

## Repository map

```text
rust/chess0-rs/           #![no_std] Rust engine, AVX2/WASM SIMD128 NNUE, Finny Tables, Lazy SMP UCI & datagen
src/engine/               TypeScript engine facade, WASM/worker bridge, IndexedDB/Cloud/Syzygy cache, puzzles & lessons
src/                      React Precision Studio workbench (Obsidian / Paper themes)
public/                   Site NNUE weights, static assets, and Cloudflare Pages `_headers` (COOP/COEP)
scripts/                  Tests, perft, matches, benchmarks, and NNUE helpers
training/                 C0NNUE04 trainer (`train_c0nnue04.py`), Rust `binpack-feeder`, Kaggle 2×T4 kernels
.github/workflows/        CI, Cloudflare Pages bundle, Phase 3 parity/NPS proof, SPRT & Stockfish calibration
```

## Documentation

- [Architecture](ARCHITECTURE.md)
- [NNUE training](training/README.md)
- [Kaggle 2×T4 training guide](training/KAGGLE_2XT4_GUIDE.md)
- [Contributing](CONTRIBUTING.md)
- [Agent guidance](AGENTS.md)
- [Code of Conduct](CODE_OF_CONDUCT.md)

## License

Chess0 is [MIT](LICENSE). PeSTO tables are attributed to the Chess Programming Wiki under CC BY-SA. Check the license of any external training dataset before reuse.
