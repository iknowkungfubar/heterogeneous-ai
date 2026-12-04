# Start Here

This repository is governed by a dependency-ordered phase system (`P00`–`P35`) and Architecture Decision Records (`ADR-0001`–`ADR-0006`) so a maintainer and an AI coding agent always work within one verified scope at a time.

## Current repository state

- **`P00`–`P17` & `P19`:** `passed` (including full M2-v3 remediation: 8:1 Mamba-2 SSD + Decoupled-RoPE MLA + `FactorEngram` + `wtable-lm` core, live `bpe-8192-v1` PDA decoding, scratch neural formalizer `HYBR-0001-FORMAL-SFT`, per-specialist held-out calibration, and monotonic consensus).
- **`P18` & `P20`–`P24`:** `passed-smoke-only` (`remediating` under [`ADR-0005`](docs/decisions/ADR-0005-core-remediation-and-hybrid-architecture.md) and [`ADR-0003`](docs/decisions/ADR-0003-evaluation-before-multimodality.md) because their current synthetic/smoke tasks do not meet full scientific criteria).
- **`P25`–`P35`:** `blocked` until `P18` and `P20`–`P24` pass non-trivial remediation gates.

## Starting a session

1. Read [`README.md`](README.md), [`AGENTS.md`](AGENTS.md), [`MASTER_RUNBOOK.md`](MASTER_RUNBOOK.md), and [`docs/decisions/ADR-0005-core-remediation-and-hybrid-architecture.md`](docs/decisions/ADR-0005-core-remediation-and-hybrid-architecture.md).
2. Run on the host:

```bash
make check
python3 scripts/verify-scaffold.py
sha256sum -c SHA256SUMS.txt --quiet
```

Expected phase-check output on current `main`:

```text
First dependency-ready phase: P18 — Graph neural-network specialist (state=passed-smoke-only)
```

For GPU/ROCm work inside the pinned container:

```bash
docker compose run --rm hai pytest -m 'not slow' -q
```

3. For a fresh bootstrap scaffold check (`P00`-only layout), run `python3 scripts/verify-scaffold.py --fresh`.
4. Do **not** skip ahead to `P25+` while `P18` / `P20`–`P24` remain `passed-smoke-only`.

## Instruction for an AI coding agent

> Read `AGENTS.md`, `MASTER_RUNBOOK.md`, `ARCHITECTURE.md`, `RESEARCH_PLAN.md`, `DATA.md`, `EVALUATION.md`, `SECURITY.md`, `REPRODUCIBILITY.md`, `docs/task-graph.yaml`, `docs/status/phase-state.yaml`, `experiments/registry.yaml`, and the active phase plan or remediation ADR (`ADR-0005` / `ADR-0006`). Run `make check` and `python3 scripts/verify-scaffold.py`. Work only on the first dependency-ready incomplete/remediating phase (`P18` next) unless explicitly authorized. Never start long GPU runs, alter protected verification anchors, weaken tests, use pretrained neural weights in the scratch-training path, or fabricate experiment evidence.

## Key distinction

Later `P25`–`P35` phase plans describe future target interfaces that remain `blocked` until `P18` and `P20`–`P24` are remediated. Check [`docs/status/phase-state.yaml`](docs/status/phase-state.yaml) and [`docs/phase-plans/INDEX.md`](docs/phase-plans/INDEX.md) for what is implemented vs planned.
