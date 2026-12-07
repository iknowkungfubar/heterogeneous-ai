# ADR-0012: Continual Learning, Memory-First Factual Updates, Replay, & Regression Protection (`P29`)

## Status

Proposed — Ready for `P29` Execution (`2026-12-06`). Extends [ADR-0003](ADR-0003-evaluation-before-multimodality.md), [ADR-0007](ADR-0007-stage-3-graph-and-multimodal-remediation.md), [ADR-0008](ADR-0008-unified-multimodal-routing-and-orchestration.md), and [ADR-0011](ADR-0011-compute-aware-rl-orchestration.md) within **Milestone M8 (Learned Orchestration and Lifelong Controls)** to define the memory-first factual update router, split-isolated `new-skill-v1` continual benchmark over frozen `vision-v2` (MIT `fashion-mnist-v1`), immutable pre-update snapshots, replay-protected vs naive-forgetting candidate training, anti-forgetting regression gate, canonical rollback lifecycle, and `hai continual` / `hai regression` CLI for `P29`.

## Context

`P00`–`P28` are `passed`. In particular:
1. Explicit provenance-governed memory ([`src/hai/memory/store.py`](../../src/hai/memory/store.py)) and graph storage ([`src/hai/graph/store.py`](../../src/hai/graph/store.py)) already distinguish `working`, `episodic`, `semantic`, and `procedural` stores with `untrusted` / `candidate` / `verified` trust levels, validation evidence IDs, and conflict linking.
2. Canonical `vision-v2` ([`ConvStemViT`](../../src/hai/models/vision.py), `589,802` parameters) achieves `90.20%` accuracy on frozen MIT `fashion-mnist-v1` `TEST` (`10,000` images, `4,285` images/s on AMD RX 7900 GRE), with SHA-256-verified checkpoint and temperature calibrator artifacts.
3. No continual learning, replay buffer, snapshot manager, or pre-promotion regression gate module exists yet (`src/hai/continual/` has not been created).

Under [MASTER_RUNBOOK.md §7](../../MASTER_RUNBOOK.md#7-memory-architecture), [§11](../../MASTER_RUNBOOK.md#11-performancelifecycle), [SECURITY.md](../../SECURITY.md), and [P29-continual-learning-and-regression-protection.md](../phase-plans/P29-continual-learning-and-regression-protection.md):
- Ordinary new facts must enter explicit verified memory/graph stores rather than triggering neural weight updates;
- Genuine neural skill updates must preserve immutable pre-update snapshots, train separate candidate versions without overwriting canonical checkpoints, and use replay to prevent catastrophic forgetting;
- Every candidate must pass an objective anti-forgetting regression gate measuring both new-skill gain and old-task regression (rejecting promotion when regression exceeds tolerance while proving canonical rollback).

## Decision

Implement `P29` in `src/hai/continual/` with zero retraining or modification of canonical `artifacts/vision/vision-v2/`, strict split isolation, and zero external downloads:

### 1. Memory-First Factual Learning Boundary (`src/hai/continual/memory_first.py`, pure Python + SQLite, zero `torch`)
- Expose `classify_and_route_update(update_request, memory_store, graph_store)`:
  - When `update_kind == "factual_knowledge"` (structured entity/relation/fact updates), route strictly to `MemoryStore` (`memory_type="semantic"`) and `GraphStore` (`entities` / `relations`), returning `routed_to="explicit_memory"`, `weight_update_required=False`, `weight_updates_triggered=0`, and `neural_regression=0.0`.
  - Model-proposed facts (`source_kind="model_output"`) enter as `trust_level="untrusted"` and are excluded from `query_verified_knowledge(...)` until independently validated with `validation_evidence_id`; conflicting claims on the same `conflict_key` are flagged explicitly (`status="conflict"` + `conflicts_with` link).
  - Factual rollback executes instantaneously via `MemoryStore.delete(item_id)` tombstoning with zero neural weight changes.
  - Only `update_kind == "skill_update"` routes to the governed candidate neural training pipeline (`routed_to="continual_skill_pipeline"`, `weight_update_required=True`).

### 2. Split-Isolated `new-skill-v1` Benchmark, `TRAIN` Replay Buffer, & Immutable Snapshot (`dataset.py`, `registry.py`, pure Python + NumPy)
- Construct `data/continual/new-skill-v1/` deterministically from strictly disjoint MIT `fashion-mnist-v1` splits (`source_overlap_with_train: false`) under a severe OOD perceptual transform unseen by canonical `vision-v2` (**90°-clockwise rotation + grayscale contrast inversion**, `255 - np.rot90(img, k=-1)`):
  - `train.npz`: `12,000` class-balanced (`1,200`/class) samples drawn strictly from `fashion-mnist-v1/train.npz` (`seed=1337`),
  - `validation_cal.npz`: `1,500` class-balanced (`150`/class) samples drawn strictly from `fashion-mnist-v1/validation_cal.npz`,
  - `validation_eval.npz`: `1,500` class-balanced (`150`/class) samples drawn strictly from `fashion-mnist-v1/validation_eval.npz`,
  - `test.npz`: `2,500` class-balanced (`250`/class) samples drawn strictly from `fashion-mnist-v1/test.npz`.
- Persist `data/continual/new-skill-v1/manifest.json` + `.sha256` sidecars recording upstream `fashion-mnist-v1` split SHA-256s, transform spec (`rot90_cw_invert`), split counts, and `source_overlap_with_train: false`.
- `prepare_continual_update(...)` (`hai continual prepare-update --dataset new-skill-v1`):
  - Verifies SHA-256 of canonical `artifacts/vision/vision-v2/{checkpoint.pt,calibrator.json}` read-only;
  - Saves an immutable pre-update snapshot under `artifacts/continual/snapshots/vision-v2-baseline/` (`snapshot.json` + `.sha256`, verified copy of `checkpoint.pt` + `.sha256`, `calibrator.json` + `.sha256`, `metadata.json`);
  - Builds a deterministic class-balanced `TRAIN`-only experience replay buffer (`replay-buffer-train.npz` + `.sha256`, `12,000` samples = `1,200`/class from `fashion-mnist-v1/train.npz`, `seed=1337`, zero overlap with `validation`/`test`);
  - Initializes the versioned pointer registry (`artifacts/continual/registry.json` + `.sha256`) pointing to `vision-v2-baseline`.

### 3. Candidate-Isolated Continual Training (`--no-replay` Control vs `--with-replay` Candidate, `trainer.py`, lazy `torch`)
- **Hard Non-Overwrite Guarantee:** Canonical `artifacts/vision/vision-v2/` is strictly read-only and never overwritten. Every continual run writes solely to `artifacts/continual/candidates/<candidate_id>/` with SHA-256-verified `checkpoint.pt` (`weights_only=True` via `hai.common.checkpoints`), freshly recalibrated `calibrator.json` fit strictly on disjoint `validation_cal` (old + new `validation_cal`), and `metadata.json` binding parent snapshot SHA-256, dataset manifest SHA-256, replay buffer SHA-256, seed, and hyperparameters.
- Train two controlled candidates from the verified `vision-v2-baseline` snapshot across `seeds=[1337, 2027, 31415]` (hyperparameters and selected seed locked on `validation_eval` before touching `TEST`):
  - **`vision-v2-cand-no-replay` (`--no-replay` forgetting control):** Fine-tuned exclusively on `new-skill-v1/train.npz` (`replay_ratio = 0.0`, `anchor_lambda = 0.0`) to induce genuine catastrophic forgetting and verify empirically that the regression gate catches and rejects it.
  - **`vision-v2-cand-replay` (`--with-replay` protected candidate):** Fine-tuned on balanced mini-batches mixing `new-skill-v1/train.npz` + `replay-buffer-train.npz` (`replay_ratio = 0.50` tuned on `validation_eval`) plus optional L2 anchor penalty (`anchor_lambda`, tuned on `validation_eval`) toward the frozen pre-update snapshot weights, followed by held-out temperature/isotonic recalibration on disjoint `validation_cal`.

### 4. Anti-Forgetting Regression Gate, Rollback Lifecycle, & Acceptance Criteria (`regression.py`, `P29 -> passed`, `P30 -> ready`)
- `run_regression_gate(before, after, split, ...)` evaluates `BASELINE` and `CANDIDATE` across full old-task `fashion-mnist-v1` (`3,000` `validation_eval` or `10,000` frozen `TEST`) and new-skill `new-skill-v1` (`1,500` `validation_eval` or `2,500` frozen `TEST`), reporting accuracy, held-out `ECE`/`Brier`, latency, peak ROCm VRAM, `canonical_intact`, and paired 95% bootstrap CIs (`seeds=[1337, 2027, 31415]`, `1,000` iterations) for:
  - `new_skill_gain = acc_new(CANDIDATE) - acc_new(BASELINE)`
  - `old_task_regression = acc_old(BASELINE) - acc_old(CANDIDATE)` (positive = forgetting)
  - `ece_regression = ece_old(CANDIDATE) - ece_old(BASELINE)`
- **Hard Regression Tolerance (`max_old_task_regression = 0.015`, `min_new_skill_gain = 0.30`, `max_ece_regression = 0.025`):**
  - Approve (`promoted = True`, `decision = "approve_candidate"`) ONLY when `new_skill_gain >= 0.30` (with paired 95% CI `> 0`), `old_task_regression <= 0.015` (and paired 95% upper bound `<= 0.020`), `ece_regression <= 0.025`, and `canonical_intact == True`.
  - Otherwise reject (`promoted = False`, `decision = "reject_regression_exceeded"`), blocking promotion and retaining `BASELINE`.
- **Rollback Lifecycle (`promote_candidate` & `rollback_to_snapshot`):** Atomic pointer update in `artifacts/continual/registry.json` (+ `.sha256`), refusing promotion of rejected candidates and verifying `rollback_to_snapshot("vision-v2-baseline")` restores the exact canonical snapshot SHA-256 with `0.00 pp` drift.
- **Promote `P29 -> passed` (and unlock `P30 -> ready`) ONLY when ALL hold on frozen `TEST` (`require_real_checkpoints=True`):**
  1. **Gate 1 (Memory-First Factual Learning):** `100%` of factual updates route to `MemoryStore` + `GraphStore` (`0` weight updates, `0.00%` neural forgetting), untrusted model facts remain isolated until validated, conflicts link explicitly, and tombstoning factual rollback succeeds cleanly.
  2. **Gate 2 (Catastrophic Forgetting Caught & Rejected):** Naive `--no-replay` candidate suffers measurable old-task forgetting (`old_task_regression > 0.015`) and is strictly rejected (`promoted == False`, `decision == "reject_regression_exceeded"`) by `hai regression run`.
  3. **Gate 3 (Replay-Protected Gain Within Tolerance):** `--with-replay` candidate achieves `>= +30.0 pp` new-skill gain on frozen `new-skill-v1` `TEST` (paired 95% CI `> 0`) while keeping old-task `fashion-mnist-v1` `TEST` regression `<= 1.5 pp` (`old_task_regression <= 0.015`, upper 95% CI `<= 0.020`) and `ece_regression <= 0.025` (`promoted == True`).
  4. **Gate 4 (Canonical Immutability & Verified Rollback):** Canonical `artifacts/vision/vision-v2/{checkpoint.pt,calibrator.json}` remain SHA-256 byte-for-byte identical, and rollback to `vision-v2-baseline` is executed and verified with zero metric drift.

### 5. Stable `P29` CLI Contract (Lazy `torch` Discipline Preserved)
Add `hai continual` and `hai regression` commands to `src/hai/cli/main.py` matching [P29-continual-learning-and-regression-protection.md](../phase-plans/P29-continual-learning-and-regression-protection.md), keeping pure-Python preparation/memory/rollback paths free of eager `torch` imports:
- `hai continual prepare-update --dataset new-skill-v1 [--config configs/continual/vision-skill-v1.yaml]`
- `hai continual route-fact --fact <text> --source-id <id> --source-kind <kind>`
- `hai continual train --with-replay | --no-replay [--dataset new-skill-v1] [--config configs/continual/vision-skill-v1.yaml] [--candidate-id <id>]`
- `hai continual rollback --to BASELINE [--config configs/continual/vision-skill-v1.yaml]`
- `hai regression run --before BASELINE --after CANDIDATE [--split validation|test] [--config configs/continual/vision-skill-v1.yaml] [--require-real-checkpoints]`

## Alternatives Considered

1. **Direct weight updates on `HYBR-0001` language model for new facts:** Rejected; violates [MASTER_RUNBOOK.md §7](../../MASTER_RUNBOOK.md#7-memory-architecture) (explicit memory before weights) and is slower and less cleanly diagnostic than `vision-v2`.
2. **Evaluating only `--with-replay` without a `--no-replay` forgetting control:** Rejected; without an empirical forgetting failure, the regression gate's rejection enforcement remains untested in production.
3. **In-place mutation of `artifacts/vision/vision-v2/checkpoint.pt`:** Rejected; destroys canonical rollback and violates `P29` / [MASTER_RUNBOOK.md §11](../../MASTER_RUNBOOK.md#11-performancelifecycle).
4. **Downloading an external continual-learning vision dataset:** Rejected; deterministic split-isolated `rot90_cw_invert` on already-governed MIT `fashion-mnist-v1` requires zero downloads, preserves `source_overlap_with_train: false`, and induces an authentic OOD shift.

## Consequences

- **Positive:** Establishes governed memory-first factual ingestion, immutable snapshot/candidate isolation, replay-protected continual learning, automated regression rejection, and verified canonical rollback before `P30` (`Performance optimization and model lifecycle`).
- **Negative / Cost:** Adds ~5 focused modules under `src/hai/continual/`, split-isolated `new-skill-v1` image generation (~17.5k `28x28` samples derived locally from `fashion-mnist-v1`), fast 3-seed ROCm candidate fine-tuning (`vision-v2` `589k` params), and regression suite tests.

## Evidence & References

- [MASTER_RUNBOOK.md §7: Memory Architecture](../../MASTER_RUNBOOK.md#7-memory-architecture)
- [MASTER_RUNBOOK.md §11: Performance / Lifecycle](../../MASTER_RUNBOOK.md#11-performancelifecycle)
- [ADR-0007: Stage 3 Graph & Multimodal Remediation](ADR-0007-stage-3-graph-and-multimodal-remediation.md)
- [ADR-0011: Compute-Aware RL Orchestration](ADR-0011-compute-aware-rl-orchestration.md)
- [P29 Phase Plan](../phase-plans/P29-continual-learning-and-regression-protection.md)
- [P29 Implementation Plan](../phase-plans/P29-IMPLEMENTATION-PLAN.md)
