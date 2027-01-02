# AGENTS.md — repository guidance

This repository combines a `#![no_std]` Rust chess engine (`rust/chess0-rs`, compiled to native AVX2 and WebAssembly SIMD128/Scalar), a TypeScript facade + React workbench (`src/`), `C0NNUE04` NNUE training tools (`training/`), and GitHub Actions workflows. Read this file before making changes.

## Project references

- [Architecture](ARCHITECTURE.md)
- [Contribution guide](CONTRIBUTING.md)
- [NNUE training guide](training/README.md)
- [Kaggle 2×T4 training guide](training/KAGGLE_2XT4_GUIDE.md)

## Before making changes

1. Run `git status --short --branch` and `git log --oneline -10`.
2. Read the relevant architecture and contributor sections.
3. Preserve changes already present in the working tree; do not revert or stage work you did not author.

## Verification gates

| Change | Required checks |
| --- | --- |
| Any TypeScript / UI change | `npx tsc --noEmit` and `npm test` (`ci.yml`) |
| Rust engine (`rust/chess0-rs/`) | `RUSTFLAGS="-D warnings"` native + `wasm32-unknown-unknown` builds, `phase3-c0nnue04-verify.yml` 0-cp parity |
| Rust `binpack-feeder` (`training/binpack-feeder/`) | `RUSTFLAGS="-D warnings" cargo build --release` |
| Move-generation semantics | `npm run perft:quick` / `perft.yml` (TS) or `chess0-cli perft` (Rust) |
| Evaluation or search strength claim | Paired `fastchess` SPRT (`phase4-search-sprt.yml`) or calibration (`sf-elo-calibration.yml`) |
| NNUE architecture or quantization (`rust/chess0-rs/src/nnue.rs`, `training/train_c0nnue04.py`, `training/binpack-feeder/src/lib.rs`) | Must maintain 0-cp parity across Python, Native AVX2, 24-ply Finny Table Refresh, WASM SIMD128, and WASM Scalar |
| Styling | Check both Obsidian Studio (dark) and Archival Paper (light) themes; keep zero Chess.com color tokens |

## Hosting & deployment rules

- **Production host:** Cloudflare Pages project **`openchess0`** → **https://openchess0.pages.dev/** (do **not** deploy to `chess0` / `chess0-1l1.pages.dev`).
- `public/_headers` MUST preserve `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: require-corp` so `SharedArrayBuffer` instant-abort remains active on first load.
- Any external resource added to `index.html` or `src/` must use CORS (`crossorigin` attribute or `mode: 'cors'`) so `COEP: require-corp` does not block it.
- Cloudflare Pages builds run on GitHub Actions (`cloudflare-build.yml`, `--base=/`, uploading `cloudflare-dist`) and deploy with `wrangler pages deploy <dir> --project-name=openchess0 --branch=main`.

## Git discipline

- Branch from `main`; use prefixes `feat:`, `fix:`, `docs:`, `chore:`, `tune:`, or `harden:`.
- Do not add `Co-authored-by:` trailers unless explicitly requested by the maintainer.
- Do not force-push `main` or commit generated binaries, `.wrangler/`, `node_modules`, or `target/`.

## Workflows & compute costs

| Workflow | Trigger | Purpose |
| --- | --- | --- |
| `ci.yml` | Push / PR | Typecheck, unit tests, strict puzzle verification |
| `cloudflare-build.yml` | Push (`main`, `feat/phase3-*`) / Dispatch | Builds `chess0-simd128.wasm` + `chess0-scalar.wasm` (`-D warnings`) and Vite `--base=/` bundle for `openchess0.pages.dev` |
| `phase3-c0nnue04-verify.yml` | Push (`feat/phase3-*`) / Dispatch | Builds native AVX2, WASM SIMD128/Scalar, `libchess0_feeder.so`, runs Rust datagen smoke, proves 0-cp parity & NPS |
| `phase4-search-sprt.yml` | Dispatch only | Portable `fastchess` SPRT (`feat` vs `main`) on identical NNUE |
| `sf-elo-calibration.yml` | Dispatch only | Portable `fastchess` calibration gauntlet against Stockfish `UCI_Elo` levels |
| `deploy.yml` | `workflow_dispatch` | Legacy GitHub Pages fallback (`--base=/chess0/`) |
| `perft.yml`, `nnue-*.yml`, `tune.yml` | Specific paths / Dispatch | Perft, legacy TS NNUE gates, and Texel tuning |

## UI styling

Use the semantic tokens in `src/index.css` (`bg-surface`, `bg-sunken`, `text-ink-2`, `border-line`, `text-accent-text`, `.btn-primary`, `.field`, `.seg`). Keep flat Precision Studio aesthetics (no gradients, no glassmorphism, no Chess.com green/charcoal palette) and verify both themes.
