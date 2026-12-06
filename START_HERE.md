# Start Here

This repository is governed by a dependency-ordered phase system (`P00`–`P35`) and Architecture Decision Records (`ADR-0001`–`ADR-0007`) so a maintainer and an AI coding agent always work within one verified scope at a time.

## Current repository state

- **`P00`–`P24`:** `passed` (including full M2-v3 core remediation under [`ADR-0005`](docs/decisions/ADR-0005-core-remediation-and-hybrid-architecture.md)/[`ADR-0006`](docs/decisions/ADR-0006-stage-2b-neuro-symbolic-and-calibration-remediation.md), and Stage 3 inductive GNN, MIT `fashion-mnist-v1` vision/alignment/VQA, and speaker-disjoint `fsdd-v1` audio/CTC ASR remediations under [`ADR-0007`](docs/decisions/ADR-0007-stage-3-graph-and-multimodal-remediation.md)).
- **`P25`:** `ready` — Unified multimodal router and expert orchestration (unlocked with SHA-256-verified `stage3_experts` adapters).
- **`P26`–`P35`:** `blocked` until upstream dependencies pass.

## Starting a session

1. Read [`README.md`](README.md), [`AGENTS.md`](AGENTS.md), [`MASTER_RUNBOOK.md`](MASTER_RUNBOOK.md), and [`docs/decisions/ADR-0007-stage-3-graph-and-multimodal-remediation.md`](docs/decisions/ADR-0007-stage-3-graph-and-multimodal-remediation.md).
2. Run on the host:

```bash
make check
python3 scripts/verify-scaffold.py
sha256sum -c SHA256SUMS.txt --quiet
```

Expected phase-check output on current `main`:

```text
First dependency-ready phase: P25 — Unified multimodal router and expert orchestration (state=ready)
```

For GPU/ROCm work inside the pinned container:

```bash
docker compose run --rm hai pytest -m 'not slow' -q
```

3. For a fresh bootstrap scaffold check (`P00`-only layout), run `python3 scripts/verify-scaffold.py --fresh`.
4. Work only on the active ready milestone (`P25`); do **not** skip ahead to `P26+` while `P25` remains incomplete.

## Instruction for an AI coding agent

> Read `AGENTS.md`, `MASTER_RUNBOOK.md`, `ARCHITECTURE.md`, `RESEARCH_PLAN.md`, `DATA.md`, `EVALUATION.md`, `SECURITY.md`, `REPRODUCIBILITY.md`, `docs/task-graph.yaml`, `docs/status/phase-state.yaml`, `experiments/registry.yaml`, and the active phase plan (`docs/phase-plans/P25-unified-multimodal-router-and-expert-orchestration.md`). Run `make check` and `python3 scripts/verify-scaffold.py`. Work only on the first dependency-ready phase (`P25` next) unless explicitly authorized. Never start long GPU runs, alter protected verification anchors, weaken tests, use pretrained neural weights in the scratch-training path, or fabricate experiment evidence.

## Key distinction

`P25` (`ready`) builds unified multimodal routing over verified core and Stage 3 specialists (`P00`–`P24`), while later `P26`–`P35` phase plans describe downstream roadmap interfaces that remain `blocked`. Check [`docs/status/phase-state.yaml`](docs/status/phase-state.yaml) and [`docs/phase-plans/INDEX.md`](docs/phase-plans/INDEX.md) for what is implemented vs planned.
