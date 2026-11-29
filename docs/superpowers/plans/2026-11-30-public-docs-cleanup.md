# Chess0 Public Documentation Cleanup Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [x]`) syntax for tracking.

**Goal:** Remove stale internal/status documentation and make Chess0's maintained docs accurate and easy to navigate.

**Architecture:** Keep one concise public entry point in `README.md`, with durable technical, contributor, and NNUE guides linked from it. Treat checked-in code and workflows as the source of truth; remove docs that describe completed work as future work or publish machine-specific operational history.

**Tech Stack:** Markdown; existing TypeScript engine scripts, Python NNUE training scripts, and GitHub Actions workflows as documentation sources.

**Spec:** `docs/superpowers/specs/2026-11-30-public-docs-cleanup-design.md`

## Global Constraints

- Treat checked-in code and package scripts as the authority for current capabilities and commands.
- Keep claims measurable and avoid unsupported Elo or benchmark promises.
- Remove references to `ROADMAP.md`, `handover.md`, and `agentchat.md` from maintained docs.
- Preserve the architecture, contribution, conduct, license, and hero image assets.
- Do not change application code, training behavior, workflows, or project priorities.

## Review Focus

- Links to removed docs must be gone; search every Markdown file for their paths.
- NNUE deployment claims must agree with `src/engine/worker.ts` and `public/nnue-v1.bin`.
- Every documented command and script path must exist in `package.json`, `scripts/`, `training/`, or `.github/workflows/`.
- The README hero image and the durable architecture/contributor/conduct docs must remain.
- The final change must be documentation-only; inspect the staged and unstaged path lists.

---

### Task 1: Refresh the project and training guides

**Files:**
- Modify: `README.md`
- Modify: `ARCHITECTURE.md`
- Modify: `training/README.md`

**Interfaces:**
- Source of truth: `package.json`, `src/engine/worker.ts`, `src/engine/nnue.ts`, `scripts/gen-nnue-data.ts`, `training/nnue_train.py`, `training/sf_label.py`, and the NNUE GitHub workflows.
- Produced: an accurate README quickstart and doc map; an architecture description that reflects browser NNUE loading; a concise NNUE pipeline guide tied to current scripts.

- [x] Rewrite the README introduction and navigation in factual, restrained language; preserve the live-play link and `docs/hero.gif`, remove unsupported Elo/NPS claims, and document commands that exist in `package.json`.
- [x] Correct the README training section to describe the checked-in generator, Stockfish labeling, trainer, verification script, and browser deployment as supported by the source tree.
- [x] Correct the architecture guide's NNUE deployment description and tuning-workflow facts against the worker, tuning scripts, and Actions workflow, while retaining its technical structure.
- [x] Replace the stale click-by-click Kaggle walkthrough with a short guide to current pipeline components, inputs/outputs, and verification commands; avoid stale quota, status, or dataset promises.
- [x] Review all links and command/path references in the three files against the repository; confirm `docs/hero.gif` remains referenced and present.

### Task 2: Repair contributor and agent guidance

**Files:**
- Modify: `AGENTS.md`
- Modify: `CONTRIBUTING.md`

**Interfaces:**
- Consumes: the documentation map from Task 1 and the repository's existing test, build, perft, and NNUE parity commands.
- Produces: contributor and agent instructions without references to missing or retired docs.

- [x] Remove the roadmap link from the contributor guide and point readers to the maintained architecture and setup materials.
- [x] Update agent orientation to use available repository state (`git status`, recent commits, current instructions); remove required reads/logging that depend on the absent `agentchat.md` or retired handover.
- [x] Preserve valid coding gates, branch discipline, and cost cautions for tuning/data workflows.
- [x] Search these files and the Task 1 docs for references to `ROADMAP.md`, `handover.md`, and `agentchat.md`; resolve every remaining maintained-doc reference.

### Task 3: Retire obsolete documents and audit the diff

**Files:**
- Delete: `ROADMAP.md`
- Delete: `handover.md`

**Interfaces:**
- Consumes: refreshed cross-references from Tasks 1–2.
- Produces: no obsolete status docs and a documentation-only branch suitable for review.

- [x] Delete the stale roadmap and internal handover document.
- [x] Run a repository-wide Markdown reference search and `git diff --check`; fix broken references or whitespace issues.
- [x] Inspect `git diff --name-status` and the full diff to confirm only the design/plan artifacts and intended documentation files changed; confirm no runtime code, workflows, or assets changed.
