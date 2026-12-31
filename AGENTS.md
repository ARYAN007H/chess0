# AGENTS.md — repository guidance

This repository combines a TypeScript chess engine, a React workbench, NNUE training tools, and GitHub Actions workflows. Read this file before making changes.

## Project references

- [Architecture](ARCHITECTURE.md)
- [Contribution guide](CONTRIBUTING.md)
- [NNUE training guide](training/README.md)

## Before making changes

1. Run `git status --short --branch` and `git log --oneline -10`.
2. Read the relevant architecture and contributor sections.
3. Preserve changes already present in the working tree; do not revert or stage work you did not author.

## Verification gates

| Change | Required checks |
| --- | --- |
| Any source change | `npx tsc --noEmit` |
| Engine, UI, or scripts | `npm test` |
| Move-generation semantics in `position.ts`, `movegen.ts`, or `types.ts` | `npm run perft:quick`; run full `npm run perft` before a PR |
| Evaluation or search strength claim | `npm run bench`; report the measured result |
| `src/engine/nnue.ts` or `training/nnue_train.py` | Keep mirrored specs aligned and compare `nnue-verify.ts` output with Python reference evals; the smoke workflow automates this check when run |
| Styling | Check light and dark themes |

The engine invariants are documented in [ARCHITECTURE.md](ARCHITECTURE.md): no DOM in `src/engine/`, no avoidable allocation on the hot path, and incremental state must match recomputed state after make/unmake walks.

## Git discipline

- Branch from `main`; use names such as `feat/<area>-<topic>` or `docs/<area>-<topic>`.
- Use commit prefixes from the project history: `feat:`, `fix:`, `docs:`, `chore:`, `tune:`, or `harden:`.
- Do not force-push `main` or commit directly to `main` unless the maintainer explicitly asks.
- Stage only files you created or changed. Inspect `git diff` before staging if ownership is unclear.
- Do not commit generated training binaries, `node_modules`, or scratch/worktree directories.

## Coordination and workflow costs

- Check the current branch and working tree before concurrent work. Coordinate with the maintainer before changing work owned by another session.
- Merges, releases, deployments, and manual workflow dispatches require maintainer direction.
- Data generation and tuning workflows consume GitHub Actions time and may produce large artifacts. Do not dispatch them without maintainer direction.

| Workflow | Purpose | Caution |
| --- | --- | --- |
| `deploy.yml` | Build and publish the GitHub Pages site from `main` | Runs automatically on pushes to `main` |
| `ci.yml` | Typecheck, unit tests, and strict puzzle verification | Runs on pushes and pull requests |
| `perft.yml` | Move-generation gate, including start-position perft(6) | Runs on engine changes |
| `nnue-wasm.yml` | Rebuild the NNUE WASM SIMD kernel | Runs when the kernel sources change |
| `nnue-gate.yml` | Match candidate networks against the site champion | Uses Actions time |
| `tune.yml` | Run evaluation tuning and match gates | Uses Actions time; maintainer-directed |
| `nnue-data.yml` | Generate and merge self-play NNUE data | Uses Actions time and creates artifacts |
| `nnue-sf-labels.yml` | Relabel NNUE positions with Stockfish | Can be a long-running CPU workflow |
| `nnue-smoke.yml` | Validate a small NNUE training run and parity | Smoke-sized validation workflow |

## UI styling

Use the semantic tokens in `src/index.css` (`bg-surface`, `bg-sunken`, `text-ink-2`, `border-line`, `text-accent-text`, `.btn-primary`, `.field`, `.seg`, and related classes). Add or update tokens instead of introducing arbitrary colors, and check both themes.
