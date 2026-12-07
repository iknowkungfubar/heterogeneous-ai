# Heterogeneous AI Research Platform

[![CI](https://github.com/iknowkungfubar/heterogeneous-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/iknowkungfubar/heterogeneous-ai/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A local-first research platform testing whether a collection of small, architecturally diverse specialists outperforms a homogeneous language-model baseline at practical consumer compute.

The project combines scratch-trained hybrid neural models (`8:1` Mamba-2 SSD + Decoupled-RoPE Multi-Head Latent Attention + `FactorEngram` + `wtable-lm`) with deterministic SymPy/Z3 reasoning, LIFO-stack PDA grammar-constrained decoding (`bpe-8192-v1`), explicit memory, retrieval, provenance, verification, per-specialist calibrated uncertainty, and leakage-free routing. Every component remains only when measured experiments show that it earns its complexity.

## Current status

- **Completed phases (`passed`):** `P00`–`P28` (core `Mamba-2 SSD` + `8:1 Hybrid Core`, explicit memory/retrieval/knowledge graph, Stage 3 graph/vision/multimodal/audio/speech specialists, `P25` unified multimodal routing, `P26` GridWorld world model, `P27` exact/world-model planning & counterfactual reasoning, and `P28` compute-aware RL orchestration).
- **Stage 2A scratch language & sequence baselines (full `4,245`-block / `2,173,440`-token `tinystories-smoke-v1` `VALIDATION`, matched `4.92M` `TRAIN` tokens, AMD RX 7900 GRE `bf16`):**
  - Legacy `TFRM-0001`: `ppl = 1243.84` | `GRU-0001`: `ppl = 412.45`
  - `TMLA-0001` (`28.45M` Decoupled-RoPE MLA): `ppl = 33.26`
  - `MSSD-0001` (`33.66M` pure-PyTorch/ROCm Mamba-2 SSD): `ppl = 21.04` (`36.85%` complementarity vs `GRU-0001`)
  - **`HYBR-0001` (`34.37M` 8:1 Mamba-2 SSD + MLA + `FactorEngram` + `1.32 MB` `TRAIN`-compiled `wtable-lm`)**: **`ppl = 19.60`**
- **Core M2-v3 Milestone (`P14` under [`ADR-0005`](docs/decisions/ADR-0005-core-remediation-and-hybrid-architecture.md) & [`ADR-0006`](docs/decisions/ADR-0006-stage-2b-neuro-symbolic-and-calibration-remediation.md)):** `passed`. On the frozen `576`-sample `core-objective-v3` `TEST` suite (`require_real_checkpoints: true`), `heterogeneous-core` achieved **`96.88%`** accuracy (`558/576`, `95%` CI `[0.9549, 0.9826]`, `99.83%` coverage, `97.04%` selective accuracy, `ECE = 0.0233`, `Brier = 0.0239`), outperforming `symbolic-only` (`66.67%`), standalone neural/table specialists (`9.38%–31.77%`), empirical majority (`8.85%`), and matching `all-experts` (`96.88%`) with **`4.91x` fewer calls/request** (`1.222` vs `6.000`), **`8.88x` fewer active parameters** (`11.30M` vs `100.30M`), and **`252x` lower median latency** (`0.027 ms` vs `6.880 ms`).
- **Stage 3 Graph & Multimodal Remediation (`P18`, `P20`–`P24` under [`ADR-0007`](docs/decisions/ADR-0007-stage-3-graph-and-multimodal-remediation.md)):** `passed`. All six milestones cleared frozen `TEST` gates against empirical baselines (`P18-v2` `56.01%` vs `43.13%` `FeatureOnlyMLPV2`; `P20-v2` `90.20%` vs `83.97%` `LinearPixelProbe` on MIT `fashion-mnist-v1`; `P21-v2` `32.62%`/`33.20%` exact `R@1` on `1,024` collision-free scenes; `P22-v2` `40.13%` retained `projection` vs `29.00%` `text-only` on balanced `visual-objective-v2`; `P23-v2` `84.00%` vs `68.20%` `LinearAudioProbe` on speaker-disjoint `fsdd-v1`; `P24-v2` `23.80%` `WER` / `40.63%` exact sequence match vs `88.26%` majority `WER`), exposing five SHA-256-verified `stage3_experts` adapters.
- **Unified Multimodal Routing (`P25` under [`ADR-0008`](docs/decisions/ADR-0008-unified-multimodal-routing-and-orchestration.md)):** `passed`. On frozen `multimodal-routing-v1` `TEST` (`1,512` valid + `36` corrupt untagged requests across `all_experts`, `require_real_checkpoints: true`), `router-v4` achieved **`63.62%`** (`962/1512`, paired 95% CI **`[+0.79 pp, +3.11 pp]`** over `modality-rule` `61.71%`; `cost_adjusted_utility = 0.6103` vs `0.5353`), cutting calls **`11.04x`** (`0.996/req`) and active parameters **`13.36x`** (`1.32M/req`) vs `all-experts`, with `0.00%` irrelevant expensive calls, `100.00%` (`36/36`) corrupt isolation, and `ECE = 0.0517`.
- **World Model (`P26` under [`ADR-0009`](docs/decisions/ADR-0009-world-model-and-horizon-rollouts.md)):** `passed`. On frozen `gridworld-v1` `TEST` (`128` unseen BFS-solvable layouts, `768` trajectories, `require_real_checkpoints: true`), retained scratch `GridWorldTransitionNet` (`world-model-v1`, `1,037,194` params) achieved **`100.00%`** (`H=1`), **`100.00%`** (`H=2`), **`99.74%`** (`H=5`), and **`99.61%`** (`H=10`, `95%` CI `[0.9909, 1.0000]`) exact state accuracy with **`0.00%` illegal states**, calibrated `ECE = 0.0019`, and `100%` `provenance: "simulation"`, beating `copy-state` (`8.98%` `H=10`), `naive-kinematics` (`8.20%` `H=10`), `linear-transition` (`8.98%` `H=10`), and controlled `LatentJEPAWorldModel` (`world-jepa-v1`, `89.06%` `H=10`).
- **Planning & Counterfactual Reasoning (`P27` under [`ADR-0010`](docs/decisions/ADR-0010-planning-and-counterfactual-reasoning.md)):** `passed`. On frozen `gridworld-v1` `TEST` (`128` unseen layouts, `require_real_checkpoints: true`), exact `BFS` and `A*` reached **`100.00%`** (`A*` `3.61x` fewer mean expansions: `6.44` vs `23.26`, `path_optimality_ratio = 1.000`); batched `world-model-search` (`world-model-v1`, `tau = 0.70`) achieved **`99.22%`** real goal success (`127/128`, **`+75.00 pp`** vs `random-walk` `24.22%`, `1.000` optimality, `0.78%` model-induced failures, `0.00%` hazard collisions); calibrated uncertainty gating (`tau = 0.70` vs `0.00`) on `world-jepa-v1` raised selective accuracy on standard `TEST` (`100.00%` vs `99.22%`) and `64` disjoint `L >= 10` key-door stress layouts (`85.71%` vs `26.56%`, `2.5x` lower model-induced failures); and counterfactual action/intervention ranking reached **`100.00%`** (`256/256` vs `48.44%` random / `0.39%` `copy-state`) with `100%` `provenance: "simulation"` and `verified: False`.
- **Compute-Aware RL Orchestration (`P28` under [`ADR-0011`](docs/decisions/ADR-0011-compute-aware-rl-orchestration.md)):** `passed` (`rl_promoted: false`, `retained_default_router: xgboost-router-v1`). On frozen `multimodal-routing-v1` `TEST` (`1,512` valid + `36` corrupt, `require_real_checkpoints: true`), `rl-router-v1` passed all Mandatory Gates 1–4 (`0` guard violations, `36/36` `100.00%` corrupt isolation, `0.00%` irrelevant expensive calls, `10.96x` fewer expert calls vs `all-experts`, lowest `ECE = 0.0288`, and statistically beat `router-v4` by `+0.0240` reward with paired 95% CI `[+0.0129, +0.0355]`), while fair `TRAIN`-fitted `xgboost-router-v1` achieved higher reward (`0.4811` vs `0.4759`), accuracy (`64.35%` vs `64.09%`), utility (`0.6205` vs `0.6155`), and lower calls (`0.9385` vs `1.0040`). See [`P28-rl-orchestration-2026-12-06.md`](docs/experiment-reports/P28-rl-orchestration-2026-12-06.md) and [`rl-router-v1.md`](docs/model-cards/rl-router-v1.md).
- **Next ready phase:** `P29` (`Continual learning and regression protection`, `state=ready`; plan & gate defined in [`ADR-0012`](docs/decisions/ADR-0012-continual-learning-and-regression-protection.md) and [`P29-IMPLEMENTATION-PLAN.md`](docs/phase-plans/P29-IMPLEMENTATION-PLAN.md)).

The primary research track is trained strictly from random initialization (`TRAIN`-only compiled tables allowed). External pretrained neural checkpoints are never silently used, and negative results remain part of [`experiments/registry.yaml`](experiments/registry.yaml).

## Research question

> Can architecturally diverse specialist models plus deterministic reasoning, explicit memory, verification, calibrated uncertainty, and learned routing improve quality, coverage, and efficiency over a substantially more homogeneous baseline?

Quality is evaluated together with coverage, latency, active experts, memory, and compute. A negative result is a valid result.

## Target architecture

```text
input and modality manager
            │
      typed representations + TRAIN-compiled wtable priors
            │
       leakage-free executive router (OOD-gated)
            │
  specialists (8:1 Hybrid Mamba-2/MLA/FactorEngram, wtable-lm,
               HYBR-0001-FORMAL-SFT, Symbolic SymPy/Z3, Stage 3 GNN/Vision/Fusion/Audio/CTC-ASR)
            │
  bpe-8192-v1 LIFO-stack PDA grammar constraint + operand grounding
            │
  per-specialist held-out calibration + deterministic verification
            │
  monotonic evidence-hierarchy consensus → answer or abstain
            │
        traceable experience / memory / knowledge graph
```

Later phase entries (`P29`–`P35`) describe the planned continual learning, lifecycle, and deployment roadmap; see [`docs/status/phase-state.yaml`](docs/status/phase-state.yaml) for exact phase readiness.

## Reproducible project contract

The repository is governed by these documents:

- [`MASTER_RUNBOOK.md`](MASTER_RUNBOOK.md) — authoritative specification and lifecycle.
- [`AGENTS.md`](AGENTS.md) — operating contract for coding agents and contributors.
- [`docs/research/heterogeneous-edge-intelligence-v2.md`](docs/research/heterogeneous-edge-intelligence-v2.md) — corrected mathematical architecture specification.
- [`docs/decisions/`](docs/decisions/) — Architecture Decision Records (`ADR-0001` through `ADR-0012`).
- [`docs/status/phase-state.yaml`](docs/status/phase-state.yaml) — machine-readable progress state.
- [`docs/task-graph.yaml`](docs/task-graph.yaml) — phase dependencies and deliverables.
- [`docs/phase-plans/`](docs/phase-plans/) — executable plans for `P00`–`P35` plus remediation plans.
- [`experiments/registry.yaml`](experiments/registry.yaml) — immutable experiment record contract (`git_commit` + `main_commit`).
- [`SHA256SUMS.txt`](SHA256SUMS.txt) & [`REPO_TREE.txt`](REPO_TREE.txt) — integrity checksums and tracked file layout.

The execution rule is simple: inspect the current state, work only on the first dependency-ready phase (or approved remediation ADR scope), capture evidence, and never declare a failed or smoke-only gate `passed`.

## Quick start

```bash
git clone https://github.com/iknowkungfubar/heterogeneous-ai.git
cd heterogeneous-ai

make check
python3 scripts/verify-scaffold.py
sha256sum -c SHA256SUMS.txt --quiet
```

Inside the pinned ROCm container (`AMD RX 7900 GRE / gfx1100`):

```bash
docker compose run --rm hai pytest -m 'not slow' -q
docker compose run --rm hai ./scripts/gpu-smoke.sh
```

Review [`START_HERE.md`](START_HERE.md) before beginning work. Do not install the ROCm ML stack globally on the host.

## Local experiment UI

The repository includes a loopback-only MLflow UI (`127.0.0.1:5000`) for viewing training and evaluation runs, metrics, parameters, and JSON result artifacts:

```bash
make mlflow-up
make mlflow-url
# open http://127.0.0.1:5000
```

Run training with tracking enabled through the Compose service network:

```bash
MLFLOW_TRACKING_URI=http://mlflow:5000 \
  docker compose run --rm hai python -m hai.cli.main train \
  --model configs/models/hybrid-8-1.yaml \
  --tokenizer artifacts/tokenizers/bpe-8192-v1/tokenizer.json \
  --dataset-manifest data/manifests/tinystories-smoke.yaml \
  --max-steps 30 --experiment tracked-hybrid-smoke
```

MLflow data stays in the ignored local `artifacts/mlflow/` directory and binds only to loopback on the host.

## Repository map

| Path | Purpose |
| --- | --- |
| `src/hai/` | Python package (`models/`, `memory/`, `decoding/`, `experts/`, `routing/`, `calibration/`, `verification/`, `evaluation/`, `world/`, `planning/`, `reinforcement/`, `common/`) |
| `tests/` | Unit, integration, smoke, regression, and acceptance tests |
| `configs/` | Environment, data, model (`hybrid-8-1`, `mamba2-ssd`, `transformer-mla`, `gnn-v2`, `vision-v2`, `multimodal-v2`, `fusion-v2`, `audio-v2`, `world`, `world-jepa`), planning (`gridworld-plan-v1`), reinforcement (`orchestration-v1`), routing, benchmark, and ablation configs |
| `scripts/` | Scaffold, environment, experiment, backup, and verification commands |
| `docs/` | Architecture spec, phase plans, ADRs (`ADR-0001`–`ADR-0012`), dataset/model cards, and experiment reports |
| `experiments/` | Registry and immutable run-record boundary |
| `data/` | Data-layout placeholders and manifests; raw/processed datasets are excluded from Git |
| `artifacts/` | Generated-artifact layout; binaries/checkpoints/tables are excluded from Git |

## Data and model integrity

- `TRAIN`, `VALIDATION` (split disjointly into `validation_cal` and `validation_eval`), and `TEST` have strict separate roles.
- Checkpoints, `wtable-lm` banks, routers, and calibrators verify SHA-256 sidecars/manifests **before** deserialization (`safetensors` or `torch.load(..., weights_only=True)`).
- Primary-track weights initialize randomly; compiled `wtable-lm` tables are built deterministically from governed `TRAIN` splits only.
- Generated checkpoints, raw datasets, secrets, and local service state are excluded from Git.

## Security and responsible contribution

Read [`SECURITY.md`](SECURITY.md) before adding data, tools, services, or model capabilities. Neural and RL components do not receive unrestricted host-shell access; checkpoint loading prohibits `weights_only=False` and missing checksums; archive ingestion blocks path traversal and symlinks; and `CONTRIBUTING.md` governs PRs and ADRs.

## Hardware and runtime

The reference target is a Linux system with an AMD Radeon RX 7900 GRE (`gfx1100`, `16 GB` VRAM, `32 GB` system RAM) running the pinned ROCm/PyTorch container described in [`configs/environments/rocm.yaml`](configs/environments/rocm.yaml) (`requirements.lock.txt`).

## License

Repository code and documentation are licensed under the MIT License. Dataset, model, and third-party dependency licenses remain applicable and must be documented in their respective cards.
