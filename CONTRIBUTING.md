# Contributing to Chess0

Chess0 is a TypeScript chess engine with a React workbench and NNUE training
tools. Contributions are welcome across the engine, interface, training
pipeline, tests, and documentation.

Start with the [architecture guide](ARCHITECTURE.md) for a map of the
codebase. Read [AGENTS.md](AGENTS.md) when using a coding agent and
[training/README.md](training/README.md) for NNUE data or training work.

## Getting started

```bash
npm install
npm run dev
npm test
npm run perft:quick
```

Run these commands from your fork's checkout. The development command starts
the web app and multiplayer server on port 3000.

## Areas to contribute

- Interface improvements and accessibility
- Puzzle, lesson, and opening-book content
- Engine correctness, evaluation, and search
- NNUE tooling and training documentation
- Tests and examples

## Engine invariants

1. `src/engine/` has no DOM, React, or I/O dependencies; the engine runs in a Web Worker and through UCI (`npm run uci`).
2. Keep the search hot path allocation-conscious and use the existing packed moves and preallocated state.
3. Incrementally maintained state must match a from-scratch recomputation; add coverage when introducing cached state.
4. The NNUE inference and trainer specifications must remain aligned. After changing either implementation, compare the TypeScript reference evals from `npx tsx scripts/nnue-verify.ts` with the Python output; the NNUE smoke workflow automates this comparison when run.

## Checks before a pull request

| Command | When to run |
| --- | --- |
| `npx tsc --noEmit` | Every source change |
| `npm test` | Engine, UI, or script changes |
| `npm run perft` | Move-generation or position-state changes |
| `npm run bench` | Evaluation or search changes; include results in the PR |
| GitHub Actions `CI` | Required on every pull request: typecheck, unit tests, puzzle verification |
| `npx tsx scripts/nnue-verify.ts` | Print TS reference evals after NNUE changes; compare with Python output (the smoke workflow automates the comparison when run) |
| Visual review in light and dark themes | UI changes |

Engine strength claims should include a reproducible match run. The usage
comment at the top of `scripts/match.ts` lists its command-line options.

## Pull request process

1. Fork the repository and create a focused branch from `main` (`feat/<topic>`, `fix/<topic>`, or `docs/<topic>`).
2. Keep each pull request focused on one change.
3. Use an imperative commit subject with a project prefix such as `feat:`, `fix:`, `docs:`, or `chore:`.
4. Explain the problem, the change, and the relevant verification results.
5. Ask the maintainer before dispatching tuning or data workflows, which can use substantial Actions time.

## Code style

- Follow the surrounding TypeScript style and keep strict type checking enabled.
- Keep engine modules independent from the UI and server.
- Use the semantic color tokens in `src/index.css`; check changes in both light and dark themes.
- Avoid new runtime dependencies without maintainer discussion.

## Conduct and documentation

Follow the [Code of Conduct](CODE_OF_CONDUCT.md). If you find an error in the documentation, a focused correction is welcome.
