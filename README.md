# Chess0

Chess0 is a TypeScript chess engine with a React workbench for playing, analysis, and training.

[Play Chess0](https://aryan007h.github.io/chess0/) · [Architecture](ARCHITECTURE.md) · [Contributing](CONTRIBUTING.md)

![Chess0 playing itself](docs/hero.gif)

## What it includes

- Play against the engine, play locally with another person, or watch engine-versus-engine games.
- Analyze games with Multi-PV search, move classifications, Game Review, and an opening explorer.
- Practice with puzzles and interactive lessons.
- Play online with friends using room links or room codes.
- Run a from-scratch chess engine with three search generations, an opening book, and an optional NNUE evaluation.

## Engine overview

| Area | Implementation |
| --- | --- |
| Board | 0x88 mailbox representation |
| Move generation | Packed moves with incremental position state |
| Search | Three iterative-deepening alpha-beta search generations |
| Evaluation | PeSTO-based evaluations, with an NNUE override available for v3 |
| Parallel search | Web Workers using lazy SMP |

The engine code in `src/engine/` does not depend on the browser UI. The site worker loads `public/nnue-v1.bin` and uses it for v3 evaluation. If the network request or load fails, the worker continues with the handwritten evaluation.

See [ARCHITECTURE.md](ARCHITECTURE.md) for the engine, worker, UI, server, training, and tuning details.

## Get started

Requirements: Node.js and npm.

```bash
npm install
npm run dev
```

The development server starts the app and multiplayer server. To run the main checks or build the site:

```bash
npm test
npm run perft:quick
npm run build
```

Other useful commands:

| Command | Purpose |
| --- | --- |
| `npm run perft` | Run the full move-generation perft suite |
| `npm run bench` | Benchmark the search variants |
| `npm run uci` | Start the engine through the UCI protocol |

## NNUE training

The repository includes scripts and GitHub Actions workflows for generating training data, training a quantized network, and checking TypeScript/Python inference parity. The browser worker loads the network from `public/nnue-v1.bin`; when it cannot load the file, the engine uses its handwritten evaluation.

- `scripts/gen-nnue-data.ts` generates NDD1 self-play positions and search-score labels.
- `.github/workflows/nnue-data.yml` runs the data generator in shards and uploads a merged artifact.
- `training/sf_label.py` can relabel NDD1 positions with Stockfish scores.
- `training/nnue_train.py` trains and exports quantized weights from NDD1, CSV, or Parquet input.
- `scripts/nnue-verify.ts` prints TypeScript reference evaluations; the NNUE smoke workflow compares them with the trainer's output.
- `scripts/sync-champion-net.ts` copies an accepted network into the site's public asset path.

See [training/README.md](training/README.md) for formats, commands, and validation steps.

## Deployment

`npm run build` creates the production site in `dist/`. The
`.github/workflows/deploy.yml` workflow publishes the site to GitHub Pages
from `main`.

## Repository map

```text
src/engine/          Chess rules, search, evaluation, and engine tests
src/                 React workbench
scripts/             Perft, tests, benchmarks, UCI, tuning, and NNUE tools
training/            NNUE trainer and data-labeling tools
public/              Static site assets, including the NNUE network
server.ts            Development server and WebSocket multiplayer rooms
.github/workflows/   Deployment, tuning, and NNUE workflows
```

## Documentation

- [Architecture](ARCHITECTURE.md) — how the engine, UI, server, and training tools fit together.
- [Contributing](CONTRIBUTING.md) — setup, development rules, and pull request gates.
- [NNUE training](training/README.md) — data formats, training, and parity checks.
- [Agent guidance](AGENTS.md) — repository-specific instructions for coding agents.
- [Code of Conduct](CODE_OF_CONDUCT.md) — community expectations.

## License and attribution

Chess0 is licensed under the [MIT License](LICENSE). The PeSTO evaluation tables are attributed to the Chess Programming Wiki under CC BY-SA. Training data may come from generated self-play or external evaluation datasets; check the source dataset's terms before reuse.
