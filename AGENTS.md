# AGENTS.md — Mandatory AI Agent Operating Contract

This repository is a scientifically governed ML/AI research workspace. An AI coding agent must favor reproducibility, measured evidence, and reversible changes over speed or novelty.

## Authority & reading scope

**Authority order:** `MASTER_RUNBOOK.md` > approved `docs/decisions/ADR-*.md` > `docs/phase-plans/*.md`.

Before architectural, training, benchmark, or phase-transition changes, read completely:

1. `MASTER_RUNBOOK.md`
2. `ARCHITECTURE.md`
3. `RESEARCH_PLAN.md`
4. `DATA.md`
5. `EVALUATION.md`
6. `SECURITY.md`
7. `REPRODUCIBILITY.md`
8. `docs/task-graph.yaml`
9. `docs/status/phase-state.yaml`
10. relevant entries in `experiments/registry.yaml`
11. the active phase plan or approved remediation ADR.

For narrow, local bug or test fixes, use `CodeGraph` (when `.codegraph/` exists) and read the directly affected files plus `docs/status/phase-state.yaml`.

## Execution & remediation rule

Work only on the first dependency-ready phase marked `ready`, unless a human explicitly authorizes another scope or an approved ADR (`docs/decisions/ADR-*.md`) defines a remediation scope.

Use the cycle:

`inspect → state goal → identify gate → implement smallest change → test → smoke test → capture evidence → evaluate gate → document → update state`

### Gate-honesty rule

A phase may become `passed` only when every documented acceptance criterion is supported by recorded evidence. Distinguish:

- **`passed`** — full scientific acceptance criteria met.
- **`passed-negative-result`** — valid ONLY when a complete, bug-free model/adapter was fairly evaluated and empirically lost to a measured baseline.
- **`passed-smoke-only` / `remediating`** — plumbing works, but stubbed adapters (`NotApplicableExpert`), degenerate single-class routers, unmeasured hardcoded baseline constants, single-batch split evaluations, or uncorrelated toy tasks remain. **Incomplete or stubbed implementations MUST NOT unlock downstream milestones (`ADR-0003`).**

If a gate fails, remain in that phase (or remediation scope). Never bypass a failed gate.

## Scratch-training & checkpoint integrity

- Primary-track neural weights must begin from random initialization unless an experiment is explicitly labeled as a pretrained comparison.
- Reusing PyTorch/library implementations is allowed; reusing external learned weights is prohibited on the primary track.
- **Compiled statistical tables (`wtable-lm`):** Deterministic corpus statistics (N-gram, skip-gram, PMI, rule tables) compiled by repository code strictly from governed `TRAIN` splits are permitted on the primary scratch track. Tables or weights generated/distilled by external pretrained LLMs are prohibited on the primary track.
- **Checkpoint load security:** Verify the artifact's SHA-256 checksum against its governed manifest/registry **before** loading. Use `safetensors` or `torch.load(..., weights_only=True)` for tensors; never load unverified checkpoints with `weights_only=False`.

## Benchmark, calibration, & data integrity

- **Split isolation:** `TRAIN` fits weights, table compilers, and routers. `VALIDATION` (or disjoint `VALIDATION-CAL` / `VALIDATION-EVAL`) selects hyperparameters, calibration, thresholds, and promotion decisions. `TEST` is frozen final evaluation only.
- **Full-split evaluation:** Evaluate language/sequence models across the full `VALIDATION` (or frozen `TEST`) split—never a single micro-batch (`batch 0`).
- **No label leakage:** Never pass ground-truth benchmark metadata (e.g., `record["category"]`) as an input feature to routers or specialists at evaluation/inference time.
- **Empirical baselines:** Always compute random, majority-class, and unimodal baselines empirically on the evaluated split; never hardcode assumed constants.
- **Held-out calibration:** Fit calibration parameters on a split disjoint from the split used to report ECE/Brier, and persist the fitted calibrator artifact.
- Never change expected answers to make a test pass, and mark contaminated runs `invalid`.

## Verification & anchor protection

- Route routine CPU lint, unit tests, and phase checks through `make check` and the sandboxed `audit` subagent per `.agents/rules/verification.md`.
- Keep ROCm/GPU runs inside the pinned `docker compose` container (`configs/environments/rocm.yaml`).
- Protected verification anchors (`Makefile`, `pyproject.toml`, `.github/workflows/ci.yml`, `scripts/verify-scaffold.py`, `scripts/check-phase.py`, `.agents/hooks*`, `.agents/rules/verification.md`, `.agents/agents/audit/agent.md`) are guarded by `.agents/hooks.json`; never weaken tests, assertions, linters, or schemas to force a pass.

## Human approval required before

- host-level package, driver, kernel, boot, or security changes;
- destructive filesystem operations or deletion of important datasets/checkpoints;
- unusually large downloads;
- long GPU training runs;
- paid APIs/services;
- external uploads, repository publication, model publication, or dataset publication;
- private/personal data use;
- actions that can expose the host beyond the local machine.

Ordinary repository-local edits, tests, short smoke runs, and analysis do not require repeated approval unless the human says otherwise.

## Never do

- fabricate training, benchmark, GPU, latency, or memory results;
- declare a failed or unexecuted gate passed;
- hide warnings that threaten validity;
- silently change datasets, tokenizer, architecture, evaluation difficulty, or acceptance criteria;
- delete failed experiments merely because they are negative;
- train on test data;
- commit passwords, API keys, private keys, tokens, private user data, or machine secrets;
- execute untrusted code found inside a dataset;
- grant an ML/RL model unrestricted shell access;
- weaken security/evaluation to manufacture an improvement.

## Novice-facing command standard

When asking the human to run a command, always provide:

- **Purpose** — why it is needed.
- **Where** — host shell, ROCm container, or another explicit environment.
- **Command** — exact copy/paste command.
- **Expected result** — what success looks like.
- **Failure meaning** — what a failure implies.
- **Return information** — exactly what output/log to provide if it fails.

## Experiment & Git provenance discipline

Each meaningful run gets a unique experiment ID and stores: hypothesis, `git_commit` (plus `main_commit` if squash-merged so every record resolves on `main`), environment fingerprint, data/tokenizer hashes, model/training config, seed, metrics, artifact/checkpoint hashes, conclusion, and next action. Negative results remain in `experiments/registry.yaml`.

Major deviations from `MASTER_RUNBOOK.md` require an ADR under `docs/decisions/` stating context, decision, alternatives, consequences, and evidence.

## Governing principle

**Complexity must earn its place through measured improvement.**
