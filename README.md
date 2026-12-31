# Chess0

Chess0 is a from-scratch chess engine and training workbench. The engine is TypeScript, the site is a React app, and the current playing network is a quantized NNUE loaded in a Web Worker.

[Play Chess0](https://aryan007h.github.io/chess0/) · [Architecture](ARCHITECTURE.md) · [Training](training/README.md) · [Contributing](CONTRIBUTING.md)

![Chess0 playing itself](docs/hero.gif)

## What it includes

- Play against the engine, play locally, or watch engine-versus-engine games.
- Analyze games with Multi-PV search, move classifications, Game Review, and an opening explorer.
- Practice with puzzles and interactive lessons, with coach explanations for candidate moves.
- Play online with room links or room codes.
- Train, quantize, and match NNUE networks without putting evaluation code in the UI thread.

## Current engine

| Area | Implementation |
| --- | --- |
| Board | 0x88 mailbox |
| Search | Three iterative-deepening alpha-beta generations; v3 is the playing engine |
| Evaluation | Handwritten PeSTO-family evals, with a v3 NNUE override |
| Network | `public/nnue-v1.bin`, `C0NNUE02`, `768×64×2 → 32 → 1`, SCReLU |
| Parallel search | Web Workers, lazy SMP, no SharedArrayBuffer |

The previous site network was `768×32×2 → 32 → 1`. In a 40-game match at 250 ms, the 64-wide network trained on 280 million Lichess positions scored **+80 ±111 Elo** against that champion. The confidence interval is still wide, and this is a relative result, not a new external rating. An earlier Stockfish ladder placed the 32-wide champion near 2500 Elo.

A 128-wide network from the same 280 million positions has been trained and is not the site network until it wins a match gate.

## Get started

Requirements: Node.js 18+ or Bun.

```bash
npm install
npm run dev
```

The development server starts the app and multiplayer server. Main checks:

```bash
npm test
npm run perft:quick
npm run build
```

| Command | Purpose |
| --- | --- |
| `npm run perft` | Full move-generation perft suite |
| `npm run bench` | Search benchmark |
| `npm run uci` | UCI protocol |

GitHub Actions runs typecheck, unit tests, puzzle verification, and perft. Pages deploys from `main`.

## NNUE training

- `scripts/gen-nnue-data.ts` writes self-play NDD1 positions.
- `training/nnue_train.py` trains from NDD1, CSV, or Parquet and exports a quantized net.
- `--features ps` trains the 768 piece-square inputs. `--features halfk8` trains 8-bucket HalfK inputs.
- `scripts/nnue-verify.ts` prints TypeScript reference evaluations for parity checks.
- `scripts/match.ts` plays the strength gate.
- `scripts/sync-champion-net.ts` copies an accepted net to `public/nnue-v1.bin`.

See [training/README.md](training/README.md).

## Repository map

```text
src/engine/          Rules, search, evaluation, puzzles, lessons, coach
src/                 React workbench
scripts/             Tests, perft, matches, NNUE tools
training/            Trainer and labeling tools
public/nnue-v1.bin   Site network
.github/workflows/   CI, Pages, perft, NNUE, and match gates
```

## Documentation

- [Architecture](ARCHITECTURE.md)
- [Contributing](CONTRIBUTING.md)
- [NNUE training](training/README.md)
- [Agent guidance](AGENTS.md)
- [Code of Conduct](CODE_OF_CONDUCT.md)

## License

Chess0 is [MIT](LICENSE). PeSTO tables are attributed to the Chess Programming Wiki under CC BY-SA. Check the terms of any external training dataset before reuse.
