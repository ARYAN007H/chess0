# Public documentation cleanup design

## Intent

Make Chess0's public documentation accurate, concise, and useful to players and contributors. Retire outdated operational notes while preserving the durable technical and community guides.

## Goals and non-goals

- Refresh the README with a factual project summary, current features, setup commands, and a clear documentation map.
- Replace the obsolete NNUE notebook walkthrough with a concise guide to the current training pipeline and its source-of-truth scripts.
- Remove the dated internal `handover.md` and the roadmap whose status and phases conflict with the current code.
- Fix links and agent instructions that depend on those files or on the missing `agentchat.md`.
- Preserve the architecture, contribution, conduct, license, and hero image assets.
- Do not change application code, training behavior, workflows, or project priorities.

## Approaches

- **Focused cleanup (selected):** remove obsolete internal/status documents, refresh the README and training guide, and repair dependent references. This removes misleading information while preserving technical references.
- **Rewrite the roadmap:** retains a planning document, but requires inventing or inferring current priorities that the repository does not establish.
- **Cosmetic pass:** changes presentation only and leaves stale operational instructions published.

The focused cleanup is selected because the existing handover exposes dated machine-specific details, while the roadmap and training guide describe work that the current repository already contains.

## Constraints and implementation calls

- Treat checked-in code and package scripts as the authority for current capabilities and commands.
- Keep claims measurable and avoid unsupported Elo or benchmark promises.
- Remove references to `ROADMAP.md`, `handover.md`, and `agentchat.md` from maintained docs.
- Verify documentation links, commands, and the final diff; no application tests are needed for this docs-only change.
