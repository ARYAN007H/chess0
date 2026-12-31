# Chess0 — Architecture

Chess0 combines a `#![no_std]` Rust chess engine (`rust/chess0-rs`), a TypeScript rules/UI facade (`src/engine/`), a React Precision Studio workbench (`src/`), and a high-throughput `C0NNUE04` NNUE training stack (`training/`). Production is hosted on Cloudflare Pages project **`openchess0`** at [openchess0.pages.dev](https://openchess0.pages.dev/) with `COOP`/`COEP` cross-origin isolation enabled.

For a feature tour see the [README](README.md); for contribution mechanics see [CONTRIBUTING.md](CONTRIBUTING.md); for repository operating rules see [AGENTS.md](AGENTS.md).

## The four planes

```mermaid
graph TB
    subgraph Browser["Browser — UI thread"]
        UI["React Precision Studio<br/>useChessGame orchestrator"]
        FACADE["TS Engine facade<br/>position · legality · SAN"]
        CACHE["cloudCache.ts<br/>IndexedDB NNUE · Cloud Eval · 7-man Syzygy"]
        UI --> FACADE
        UI --> CACHE
        UI --> MP["MultiplayerSession<br/>WS + WebRTC + BroadcastChannel"]
    end

    subgraph Workers["Browser — Web Worker Pool (COOP/COEP + SAB)"]
        POOL["EnginePoolClient<br/>8B SharedArrayBuffer [stop, gen]"]
        WASM["rust/chess0-rs WASM<br/>SIMD128 / Scalar · 26 MiB NNUE"]
        TT["32 MiB Lockless Atomic TT<br/>SHARED_TT (.bss, 0B in .wasm)"]
        POOL --> WASM --> TT
    end

    subgraph Native["Native CLI (chess0-cli)"]
        UCI["Async UCI (stop, infinite, Threads 1-64, MoveOverhead)"]
        SMP["Native Lazy SMP + AVX2 + 64-slot Finny Tables"]
        DG["Native Rust Datagen (NDD1)"]
        UCI --> SMP
    end

    subgraph Train["Training & CI Plane"]
        FEED["Rust binpack-feeder (.zst -> FFI)"]
        TR["train_c0nnue04.py<br/>Dual Factorizer · WSD · EMA · DDP"]
        GATE["GitHub Actions<br/>CI · 0-cp Parity · fastchess SPRT · Cloudflare Bundle"]
        FEED --> TR -->|"verified C0NNUE04 .bin"| NET["public/nnue-v1.bin"]
        NET -.-> WASM
    end

    UI -- "move / search / SAB abort" --> POOL
    POOL -- "info / bestmove" --> UI
```

The engine **never touches the DOM**. The UI thread uses a lightweight TypeScript `Position` for legality, SAN formatting, and move classification while all search runs inside Web Workers (or native threads in `chess0-cli`).

## Primary Rust engine (`rust/chess0-rs/`)

`#![no_std]` core (`lib.rs`) shared between `chess0-simd128.wasm`, `chess0-scalar.wasm`, and the native `chess0-cli` binary (`main.rs`):

- **Board & movegen (`board.rs`, `movegen.rs`, `types.rs`)**: Bitboard representation, magic/ray attack tables, incremental Zobrist + pawn/non-pawn/minor/major material hashes, and `NnueDelta` tracking for lazy incremental accumulator updates.
- **Lockless Transposition Table (`tt.rs`)**: Global `SHARED_TT` (32 MiB, `524,288` 64-byte cache-line buckets × 4 slots = `2,097,152` entries, 100% zero-initialized in `.bss` so it adds **0 bytes** to `.wasm`). Native uses 64-bit XOR-keyed `AtomicU64` slots for tear-free Lazy SMP; `wasm32-unknown-unknown` uses a same-layout `2×AtomicU32` pair.
- **Search (`search.rs`)**:
  - Iterative deepening with aspiration windows, PVS, quiescence search, TT-first staged move picking, and 2048-ply sliding-window repetition history.
  - Phase 4 evaluation & ordering stack: 5-table + continuation correction history (`pawn`, W/B `non-pawn`, `minor`, `major`, `cont_corr`), continuation history (`cont_hist[384][384]`), capture history (`cap_hist[768][6]`) with capture LMR/malus and per-search aging, pawn-attack ordering/LMR, cutNode-aware LMR, IIR, razoring, RFP, NMP, ProbCut, and singular/double/negative extensions.
  - Multi-thread Lazy SMP diversification (`thread_id`) and `<1 ms` external abort polling (`external_stop`, checked every 1024 nodes).
- **NNUE (`nnue.rs`)**:
  - Supports legacy `C0NNUE01/02/03` and next-gen **`C0NNUE04`** (`HalfK32` `24576 → H1×2 → 8` material output buckets, `QA=255`, `QB=64`, `SCALE=400`, up to `26 MiB` `.bss` weight buffer).
  - Lazy per-pair `i16` SIMD accumulator updates (`AVX2` on x86-64, `SIMD128` `i32x4_dot_i16x8` on WASM, scalar fallback) plus **64-slot Finny Tables** (`32 buckets × 2 mirrors`) for near-free king-bucket refreshes.
- **Native UCI (`main.rs`)**: Spawns search on a dedicated worker thread so stdin stays responsive to `stop`, `isready`, and `quit`; supports `go infinite`, `Threads` (1–64 Lazy SMP helpers sharing `SHARED_TT`), `MoveOverhead` (0–2000 ms), `Hash`, `UseNNUE`, `EvalFile`, plus `bench`, `perft`, `nnue-parity`, and `datagen` subcommands.

## Browser worker pool, SAB abort & instant caches (`src/`)

- **`src/engineClient.ts`**: Wraps one Web Worker (`src/engine/worker.ts`). Guarantees every `search()` promise settles (via `bestmove`, error `id` forwarding, worker crash handler, or watchdog timer) so UI turns can never deadlock.
- **`src/enginePool.ts`**: Manages `N` diversified workers (`wasm_set_thread_id(0..N-1)`). Under Cloudflare Pages' `COOP: same-origin` + `COEP: require-corp` headers (`public/_headers`), allocates an 8-byte `SharedArrayBuffer` `[stopRequested, activeGeneration]` polled by Rust WASM's `js_should_stop()` import to abort stale searches in `<1 ms` on moves, takebacks, resets, or leader completion. Helper failures are isolated via per-worker `.catch(() => null)` and a `180 ms` post-leader cap.
- **`src/engine/cloudCache.ts`**:
  - **IndexedDB (`chess0-nnue-cache`)**: Caches downloaded NNUE binaries locally so multi-megabyte `C0NNUE04` weights load instantaneously after first visit.
  - **Lichess 7-Man Syzygy Tablebase & Cloud Eval**: CORS-safe probes with short timeouts (`1000–1200 ms`) and a 512-entry LRU cache. Provides instant depth 40–65+ Multi-PV lines and exact `<= 7`-piece endgame play (aborting local WASM when a deeper cloud/TB hit arrives), silently falling back to local Rust WASM when offline.
- **`src/engine/` (TypeScript reference core)**: Pure TS 0x88 engine powering UI legality, SAN formatting, opening book (`bookV3.ts`), move classification (`analysis.ts`), puzzles, lessons, and v1/v2 modes.

## UI plane (`src/`)

- **`useChessGame.ts`**: Central game orchestrator managing modes (`hve`, `pvp`, `puzzle`, `academy`, `eve`, `analysis`), Coach Assisted vs Competitive Elo, instant tablebase/cloud integration, and Game Review.
- **`src/index.css`**: Flat **Precision Studio** semantic token system supporting **Obsidian Studio** (dark, `#0B0D10` canvas) and **Archival Paper** (light, `#F5F4F0` canvas) with **Precision Amber** (`#E59A38`) accents, Nordic Slate / Studio Walnut / Graphite / Glacier boards, and View Transition theme switching.
- **`multiplayer.ts` + `server.ts`**: Triple-transport room sync — WebSockets (`/ws`), PeerJS WebRTC DataChannels (serverless cross-device play on Cloudflare Pages), and BroadcastChannel (multi-tab).

## Training & verification plane (`training/`, `.github/workflows/`)

- **`training/binpack-feeder/`**: Native Rust `.so` (`libchess0_feeder.so`) streaming `.binpack.zst` (via `sfbinpack`, preserving quiet castling moves while filtering checks/captures/promotions/extreme scores) and `NDD1` files through a multi-threaded reservoir shuffle into Python via C FFI with explicit `feeder_stop` shutdown safety.
- **`training/train_c0nnue04.py`**: PyTorch `C0NNUE04` trainer featuring Dual Virtual Factorizer (`HalfK32 + HalfK8 + PS`, folded on export with overflow-proof `W1_CLIP = 3.9`), AdamW + WSD cosine schedule, 2.6-power WDL loss, float-only Weight EMA, multi-pass Hugging Face shard streaming with atomic `.part` downloads and shard-cursor resume, plus native `torchrun` `DistributedDataParallel` (`DDP`).
- **Verification gates**:
  - `ci.yml`: TypeScript typecheck, unit tests, strict puzzle verification.
  - `phase3-c0nnue04-verify.yml`: `-D warnings` native + WASM SIMD128/Scalar + `libchess0_feeder.so` builds, Rust datagen smoke, **0-cp bit-exact parity** across Python / Native AVX2 / 24-ply Finny Table Refresh / WASM SIMD128 / WASM Scalar, and NPS proof.
  - `cloudflare-build.yml`: Builds `--base=/` production bundle with `_headers` and WASM binaries for `openchess0.pages.dev`.
  - `phase4-search-sprt.yml` & `sf-elo-calibration.yml`: Portable `fastchess` SPRT and Stockfish `UCI_Elo` gauntlets (manual dispatch).

## Design invariants

1. **Engine purity** — neither `rust/chess0-rs` nor `src/engine/` touches the DOM or React.
2. **Zero-byte `.bss` tables** — `SHARED_TT` and NNUE weight buffers live in zero-initialized `.bss`, keeping `.wasm` binaries under ~90 KB gzip.
3. **Incremental == recomputed** — lazy accumulators and Finny Tables must remain bit-exact with from-scratch evaluation across 24-ply random/castling walks.
4. **0-cp cross-runtime parity** — `rust/chess0-rs/src/nnue.rs`, `training/train_c0nnue04.py`, and `training/binpack-feeder/src/lib.rs` must match to 0 centipawns on every `C0NNUE04` format change.
5. **Strength claims require games** — every search or network promotion must be backed by paired `fastchess` SPRT or calibration matches.
