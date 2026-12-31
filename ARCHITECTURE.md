# Chess0 — Architecture

Chess0 combines a from-scratch TypeScript chess engine, a browser workbench,
NNUE training tools, and self-play tuning workflows. This document maps the
system: what lives where, how the pieces interact, and which invariants hold
the engine together.

For a feature tour see the [README](README.md); for contribution mechanics
see [CONTRIBUTING.md](CONTRIBUTING.md); for AI-agent operating rules see
[AGENTS.md](AGENTS.md).

## The three planes

```mermaid
graph TB
    subgraph Browser["Browser — UI thread"]
        UI["React workbench<br/>useChessGame orchestrator"]
        FACADE["Engine facade<br/>position clone · legality · SAN"]
        UI --> FACADE
        UI --> MP["MultiplayerSession<br/>WS + WebRTC + BroadcastChannel"]
    end

    subgraph Workers["Browser — Web Worker(s)"]
        W["EngineClient pool<br/>(lazy SMP fan-out)"]
        SEARCH["search / searchV2 / searchV3"]
        EVAL["PeSTO · evalV2 · evalV3 · NNUE"]
        W --> SEARCH --> EVAL
    end

    subgraph Server["server.ts (Node)"]
        WS["Express + ws<br/>room signaling & chat"]
    end

    subgraph Plane["CI / offline plane"]
        TUNE["tune-session<br/>Texel tune → SPRT match gate"]
        TRAIN["NNUE pipeline<br/>generate → label → train → verify"]
        TRAIN -->|"reviewed and synced"| NET["public/nnue-v1.bin"]
        NET -.-> EVAL
    end

    UI -- "uci move / go" --> W
    W -- "info / bestmove" --> UI
    MP <--> WS
```

The engine **never touches the DOM**. The UI thread keeps its own lightweight
`Position` for legality, SAN and game state; search lives entirely in Web
Workers, so the interface never freezes while the engine thinks.

## Engine core (`src/engine/`)

Pure TypeScript — no React, no DOM, no I/O. The engine uses typed arrays and
preallocated state to limit hot-path allocation.

### Board & moves (`types.ts`)

- **0x88 mailbox** in a single `Int8Array`: square index = `rank * 16 + file`,
  on-board iff `(sq & 0x88) === 0` — off-board tests are one AND.
- Pieces are signed `Int8` (+white / −black); `pieceIndex()` maps any piece to
  `0..11` for table lookups.
- **Moves are packed 32-bit ints**: bits 0–6 from, 7–13 to, 14–16 promotion,
  17–19 captured type, 20–22 flags. Move lists are typed arrays.

### Position state (`position.ts`)

`Position` is a mutable struct with **incrementally maintained state** updated
inside `makeMove`/`unmakeMove`:

- Zobrist hash (two 32-bit halves; en-passant hashed only when actually
  capturable)
- PeSTO mg/eg material+PST accumulators and game phase
- Piece counts per type and non-pawn material buckets
- NNUE layer-1 accumulator stack (`nnueStack`) — see below

The test suite enforces the core invariant: **after any random walk of
make/unmake, every incremental field must equal a from-scratch recomputation**
(board, hash, eval accumulators, phase, piece counts — and the NNUE
accumulators).

### Move generation (`movegen.ts`)

Pseudo-legal generation with a pin-aware cheap legality test (origin-line
discovery check). Full attack scans run only for king moves, en passant and
check evasions. Verified against the 6 standard perft positions plus a
14-position edge-case suite.

### Evaluation — three generations

| File | What it is |
| --- | --- |
| `psto.ts` + `eval.ts` | PeSTO tapered eval (mg/eg PSTs blended by phase), incrementally maintained |
| `evalV2.ts` | Extended eval: pawn structure, bishop pair, rook files, mobility, king safety |
| `evalV3.ts` | The v3 evaluation; optionally **delegates to NNUE** when an override net is set (see below) |
| `see.ts` | Static exchange evaluation, used by v2/v3 pruning and ordering |

### Search — three generations

| File | Adds |
| --- | --- |
| `search.ts` | Iterative deepening, negamax + PVS, quiescence with check evasions & delta pruning, MVV-LVA + killers + history, TT, null-move, LMR, check extension |
| `searchV2.ts` | Aspiration windows, counter-moves, reverse futility / futility pruning, SEE-based pruning |
| `searchV3.ts` | 4M-entry TT probed in search and qsearch, singular extensions, continuation/countermove/capture history, pawn-hash correction history, SEE ordering, razoring, ProbCut, late-move pruning, history pruning, quiet SEE pruning, history-modulated LMR, adaptive time management |

`bookV3.ts` implements the **hybrid opening book**: at the root, book theory
is evaluated *alongside* the full search and the engine deviates when it
calculates a stronger novelty. It also powers the UI opening explorer
(master W/D/L stats, GM repertoire, tactical presets).

### NNUE inference (`nnue.ts`)

- The site network is `768×64×2 → 32 → 1`, fully quantized, with SCReLU on
  layer 1 (`C0NNUE02`, QA=400, QB=64, SCALE=400). The loader reads H1, H2,
  and the input width from the file header, so a 32-wide or 128-wide net of
  the same format can load without a code change.
- Piece-square inputs are 768 features: 12 piece types × 64 squares, from
  each side's perspective. `C0NNUE03` selects 8-bucket HalfK inputs (6144),
  where the feature also depends on the king square. A king move rebuilds
  that side's accumulators.
- Layer 1 keeps four H1-wide accumulators per ply, slot layout
  `[V0W | V0B | V1W | V1B]`. Updates are per-move deltas; eval reads two slots.
- The little-endian header carries magic, dimensions, and quantization
  parameters. Supported magics are `C0NNUE01` (ClippedReLU), `C0NNUE02`
  (Squared ClippedReLU), and `C0NNUE03` (HalfK Squared ClippedReLU).
- Layer-2/3 inference uses a WASM SIMD kernel when the dimensions fit.
  Layer-1 accumulator deltas use the same kernel when the rebuilt module is
  present, and otherwise stay on the TypeScript path. Both paths are bit-exact.
- The feature extraction and every quantization step are **mirrored
  bit-for-bit in `training/nnue_train.py`**. `scripts/nnue-verify.ts` prints
  TypeScript reference evaluations for comparison with the trainer output;
  `.github/workflows/nnue-smoke.yml` automates this comparison when run.
- In the browser, the worker fetches `public/nnue-v1.bin` and installs it as
  the v3 evaluation override. If the fetch or load fails, search continues
  with the hand-written evaluation. Offline tools such as `scripts/match.ts`
  load candidate weights from `data/nnue-v1.bin` for validation.

## Worker protocol & lazy SMP (`engineClient.ts`, `enginePool.ts`)

- `EngineClient` wraps one Web Worker behind a promise API
  (`reset / move / undo / search / terminate`), streaming `info` events
  (depth, seldepth, nodes, nps, Multi-PV lines).
- `EnginePoolClient` fans out to N workers ("lazy SMP by message passing"):
  - every position-changing message is **broadcast** so all private
    positions stay mirrored;
  - time-based searches run on all workers, **best result wins** (deepest
    completed iteration, then most nodes) while node counts are summed for
    display; the leader (worker 0) streams `info`;
  - deterministic depth-limited searches run on the leader only — identical
    workers with independent random TT collisions would just duplicate work.
- Independent-TT message passing needs **no SharedArrayBuffer**, so SMP works
  on static hosting (GitHub Pages) as well as locally.

## UI plane (`src/`)

- **`useChessGame.ts`** is the orchestrator: one hook owning the game
  position, history with per-move analysis, modes
  (`hve / pvp / puzzle / academy / eve / analysis`), bot play styles
  (`learn / comp`), competitive Elo, puzzle and academy state, multiplayer
  session, sounds and theme. Components are thin and props-driven.
- **`analysis.ts`** turns search results into chess.com-style move
  classifications (brilliant → best → good → book → inaccuracy → mistake →
  blunder) with win-probability math (`cpToWinProb`), move accuracy and
  game-summary accuracy stats.
- **`multiplayer.ts`** is a **triple-transport** room client — server
  WebSockets (`/ws`), PeerJS WebRTC DataChannels (serverless play, because
  GitHub Pages has no backend) and BroadcastChannel (multi-tab). All state
  updates are idempotent, keyed by roomId + move ply + chat id.
- **`sound.ts` / `coachTts.ts`** — synthesized move sounds and the spoken
  coach (Web Speech API).
- Styling uses the **semantic token system** in `src/index.css`
  (`bg-surface`, `text-ink-2`, `border-line`, …) — components should never
  introduce new arbitrary hex colors; the tokens flip light/dark in one place.

## Server (`server.ts`)

A small Express app with a `ws` WebSocketServer: hands out 6-digit room
codes, relays room state (moves, chat, resign/draw flags), and — in dev mode
(`npm run dev`) — hosts the Vite middleware so the app and multiplayer run on
one port (3000). In production it serves `dist/` statically.

## Training plane (`training/`, `scripts/gen-nnue-data.ts`)

The data tools support self-play NDD1 files and external CSV or Parquet
evaluation datasets. The typical path is:

1. **Generate** self-play positions and search-score labels with
   `scripts/gen-nnue-data.ts`; `.github/workflows/nnue-data.yml` can run the
   generator in shards.
2. **Optionally relabel** an NDD1 corpus with Stockfish using
   `training/nnue_to_fen.py` and `training/sf_label.py`.
3. **Train** and export a quantized network with `training/nnue_train.py`.
4. **Verify** TypeScript/Python parity by comparing `scripts/nnue-verify.ts`
   output with the trainer's reference evaluations; the smoke workflow runs
   this comparison automatically when dispatched. Then evaluate candidates with the match
   harness.
5. **Install an accepted network** at `public/nnue-v1.bin`; the browser worker
   loads that asset. `scripts/sync-champion-net.ts` copies the candidate from
   the data directory.

See [training/README.md](training/README.md) for file formats and commands.

## Tuning plane (`scripts/tune-*.ts`)

The tuning workflow compares evaluation parameter sets through corpus tuning
and played matches:

1. `texel-tune.ts` tunes v2 or v3 evaluation parameters from a self-play
   corpus.
2. `match.ts` compares the challenger with the current champion. The workflow
   uses a sequential probability ratio test (SPRT) and can stop when the
   evidence reaches an acceptance or rejection boundary.
3. `tune-session.ts` runs the tune and match steps, updating the champion only
   when the challenger passes the gate.
4. `.github/workflows/tune.yml` generates corpus shards, runs the session,
   runs `npm test`, and pushes accepted parameters to `main`. Successful
   sessions dispatch another run unless the engine's stop variable is set;
   scheduled runs act as a recovery path if a dispatch is missed.

## Verification layers

| Layer | Command | What it proves |
| --- | --- | --- |
| Perft | `npm run perft` | move generation is exactly correct (6 standard + 14 edge-case positions) |
| Unit gates | `npm test` | FEN round-trips, make/unmake incremental state, eval mirror symmetry, known mates, SAN, insufficient material, NNUE accumulator regression |
| Parity | `npx tsx scripts/nnue-verify.ts` | Prints fixed-position TS NNUE evals for comparison; `nnue-smoke.yml` checks them against Python output |
| Bench | `npm run bench` | v1 ≥ 1 M nps and depth ≥ 9 @ 1 s gate; v2/v3 tracked for regressions |
| Play | `npx tsx scripts/match.ts` | compares engine variants in paired games; supports SPRT gates |

## Design invariants (the laws)

1. **Engine purity** — `src/engine/` contains no DOM, React or I/O code.
2. **Zero allocation on the hot path** — packed moves, typed arrays,
   preallocated undo stacks.
3. **Incremental == recomputed** — every cached field must survive the
   random-walk equivalence checks; a stale accumulator is a bug class of its
   own (the NNUE stale-slot edge case is documented in the test suite).
4. **TS ↔ Python parity** — the NNUE spec block in `nnue.ts` and
   `nnue_train.py` must never diverge; change both or neither.
5. **POV auditing** — every data path that touches pieces/colors is gated
   against perspective bugs.
6. **Strength changes need games** — assess evaluation and search changes
   with paired engine matches; the tuning workflow uses an SPRT gate.
