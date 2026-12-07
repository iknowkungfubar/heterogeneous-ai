# `P29` Implementation Plan — Continual Learning, Memory-First Updates, & Regression Protection (`ADR-0012`)

**Authority:** `docs/decisions/ADR-0012-continual-learning-and-regression-protection.md` (extends `MASTER_RUNBOOK.md` §7/§11, `SECURITY.md`, `ADR-0007`, and `docs/phase-plans/P29-continual-learning-and-regression-protection.md`)  
**Scope:** Complete `P29` (`Continual learning and regression protection`, `state=ready`) cleanly in `src/hai/continual/` with memory-first factual routing, split-isolated `new-skill-v1` continual adaptation over frozen `vision-v2`, immutable pre-update snapshots, replay protection vs catastrophic forgetting control, anti-forgetting regression gating, and canonical rollback, unlocking `P30`.  
**Verification Policy:** `.agents/rules/verification.md` (run `audit` in `MODE: BASELINE` before edits; run `make check`, `python3 scripts/verify-scaffold.py`, `sha256sum -c SHA256SUMS.txt --quiet`, and post-edit `audit` with exact `EXPECTED_FILES` before every commit).

---

## 0. Frozen Upstream Assets (DO NOT Retrain or Overwrite)

Reuse these SHA-256-verified MIT `fashion-mnist-v1` splits and canonical `vision-v2` artifacts read-only (never write to `data/processed/fashion-mnist-v1/` or `artifacts/vision/vision-v2/`):

| Artifact | Purpose / Validated Role | Exact SHA-256 |
| :--- | :--- | :--- |
| `data/manifests/fashion-mnist-v1.yaml` | Governed MIT `fashion-mnist-v1` manifest (`split_seed: 1337`) | `2338fd57e26b3a7f74b6f33433368880ff836f216198c656667d1d2c391bcec5` |
| `data/processed/fashion-mnist-v1/train.npz` | `54,000` old-task `TRAIN` images (`5,400`/class) | `620ca7c6e3084ea5f50417922c13382d0f1e6ef16d75fe2d8bcdbdcbe8883b50` |
| `data/processed/fashion-mnist-v1/validation_cal.npz` | `3,000` held-out calibration images | `9c21cf8a0b8e1ec06de37e71610d7814edc5c8adead9757d524ef3255d947694` |
| `data/processed/fashion-mnist-v1/validation_eval.npz` | `3,000` old-task `VALIDATION` evaluation images | `1efbb801bb4324ca9d84c0ac698f555e559e0a5899a8e5ad66dceb75769ab0cd` |
| `data/processed/fashion-mnist-v1/test.npz` | `10,000` frozen old-task `TEST` images (`90.20%` `vision-v2`) | `a8eb11840bd51ec1f9a40b55721781110c7b3f799efedd2b40a571c39ee04525` |
| `artifacts/vision/vision-v2/checkpoint.pt` | Canonical `ConvStemViT` (`589,802` params, immutable baseline) | `eef117a99c4e37b6dd6f8e8503202be8bec88f57b892161febd94c246eb204c8` |
| `artifacts/vision/vision-v2/calibrator.json` | Canonical held-out temperature calibrator (`vision-v2`) | `256967f1450c331b0d8ed7798ab44de399d9be9638c0a9d4192cc87ac08d4987` |
| `artifacts/vision/vision-v2/metadata.json` | Canonical `vision-v2` provenance metadata | `f970ce351ec7c26e05a9fee42bbfcfb04e8ba722b197153622102a7a104a31ba` |
| `configs/models/vision-v2.yaml` | Canonical `ConvStemViT` architecture config | `ad0a08c16353c58cda047a7d075afe613022ed9c5a5c0aec92b966047ff5c1f5` |

*(No external downloads and no retraining of canonical `vision-v2` or any Stage 1–3 / `P25`–`P28` artifact are needed for `P29`.)*

---

## 1. Critical Pre-Flight Pitfalls & Guardrails

1. **Pitfall A — Protected Verification Anchors:**
   Zero edits to `Makefile`, `pyproject.toml`, `.github/workflows/ci.yml`, `scripts/verify-scaffold.py`, `scripts/check-phase.py`, or `.agents/*` are needed in `P29`. Leave every anchor untouched so `audit` needs zero `APPROVED_ANCHOR_CHANGES`.
2. **Pitfall B — Host & GitHub Actions CI Lazy-Import Discipline (`torch` absent on CPU host/CI):**
   `.github/workflows/ci.yml` installs only `numpy pyyaml pytest ruff safetensors sympy tokenizers z3-solver` (no `torch`), and the host lacks `torch`. Keep `memory_first.py`, `dataset.py`, `registry.py`, and `hai continual prepare-update|route-fact|rollback` 100% pure Python + NumPy + SQLite (zero `torch`), deferring `import torch` and `hai.models.vision` imports inside `trainer.py` and `regression.py` functions. Guard PyTorch tests in `tests/unit/test_continual.py` with `pytest.importorskip("torch", exc_type=ImportError)`.
3. **Pitfall C — Canonical Non-Overwrite & Immutable Snapshot Integrity:**
   Never modify or overwrite anything under `artifacts/vision/vision-v2/`. Verify canonical `checkpoint.pt` + `calibrator.json` SHA-256 digests before copying them into `artifacts/continual/snapshots/vision-v2-baseline/` and assert `canonical_intact` inside `regression.py` and `rollback`.
4. **Pitfall D — Strict Split Isolation (`new-skill-v1` & Replay Buffer):**
   Generate `new-skill-v1/{train,validation_cal,validation_eval,test}.npz` strictly from the corresponding `fashion-mnist-v1` splits (`rot90_cw_invert`: `255 - np.rot90(img, k=-1)`), draw `replay-buffer-train.npz` strictly from `fashion-mnist-v1/train.npz`, fit candidate calibrators strictly on disjoint `validation_cal`, tune hyperparameters/seeds strictly on `validation_eval`, and run frozen `TEST` once after locking config.
5. **Pitfall E — Safe Deserialization & Path-Traversal Hygiene:**
   Load every `.pt` file exclusively through `verify_and_load_checkpoint` (`weights_only=True` + `.sha256` sidecar), load every `.npz` with `allow_pickle=False` after verifying its `.sha256` sidecar, and reject path traversal (`..` / external paths) on `--before` / `--after` / `--to` / `--dataset`.
6. **Pitfall F — Honest Rejection + Manifest Discipline:**
   Never weaken regression tolerances on `TEST` to force a candidate pass, and prove empirically that naive `--no-replay` triggers rejection while `--with-replay` passes. Regenerate `REPO_TREE.txt` (`+ dir` / `- file`) and `SHA256SUMS.txt` (excluding the 7 CI-excluded paths) cleanly before committing.

---

## 2. Ordered Workstreams (`WS-1` through `WS-6`)

### `WS-1`: Config & Memory-First Factual Learning Router (`configs/continual/vision-skill-v1.yaml`, `src/hai/continual/memory_first.py`)
- Create `configs/continual/vision-skill-v1.yaml` defining:
  - `id: vision-skill-v1`, `dataset_id: new-skill-v1`, `transform: rot90_cw_invert`, `vision_config: configs/models/vision-v2.yaml`, `fashion_manifest: data/manifests/fashion-mnist-v1.yaml`, `canonical_vision_dir: artifacts/vision/vision-v2`,
  - dataset split counts (`train_per_class: 1200`, `val_cal_per_class: 150`, `val_eval_per_class: 150`, `test_per_class: 250`, `replay_per_class: 1200`, `seed: 1337`),
  - training defaults (`epochs: 8`, `batch_size: 128`, `learning_rate: 0.0005`, `weight_decay: 0.01`, `replay_ratio: 0.50`, `anchor_lambda: 0.001`, `seeds: [1337, 2027, 31415]`),
  - regression gate thresholds (`max_old_task_regression: 0.015`, `max_old_task_regression_ci_upper: 0.020`, `min_new_skill_gain: 0.30`, `max_ece_regression: 0.025`, `bootstrap_seeds: [1337, 2027, 31415]`, `bootstrap_iterations: 1000`),
  - output paths (`dataset_dir: data/continual/new-skill-v1`, `continual_dir: artifacts/continual`, `snapshot_id: vision-v2-baseline`).
- Implement `src/hai/continual/memory_first.py` (pure Python + SQLite):
  - `classify_and_route_update(update_request, memory_store, graph_store)`: routes `factual_knowledge` updates into `MemoryStore` (`memory_type="semantic"`) + `GraphStore` (`entities` + optional `relations`), sets `weight_updates_triggered=0`, keeps `model_output` sources `untrusted`, links conflicts on `conflict_key`, and routes `skill_update` requests to `continual_skill_pipeline`.
  - `validate_and_query_facts(...)` and `rollback_fact_update(...)` verifying trust promotion (`validate()` -> `verified`) and instant tombstoning rollback (`delete()`).

### `WS-2`: Split-Isolated `new-skill-v1`, Replay Buffer, Snapshot, & Rollback Registry (`src/hai/continual/dataset.py`, `src/hai/continual/registry.py`, pure Python + NumPy)
- Implement `src/hai/continual/dataset.py`:
  - `apply_skill_transform(images: np.ndarray, transform: str = "rot90_cw_invert") -> np.ndarray`.
  - `build_new_skill_dataset(config_path, root, *, overwrite=False)`: builds `data/continual/new-skill-v1/{train,validation_cal,validation_eval,test}.npz` + `.sha256` + `manifest.json` + `.sha256` strictly from matching `fashion-mnist-v1` splits (`source_overlap_with_train: false`), plus `replay-buffer-train.npz` + `.sha256` strictly from `fashion-mnist-v1/train.npz`.
  - `load_new_skill_split(dataset_dir, split)` and `load_replay_buffer(path)` verifying `.sha256` sidecars before `np.load(..., allow_pickle=False)`.
- Implement `src/hai/continual/registry.py`:
  - `create_baseline_snapshot(...)`: verifies canonical `artifacts/vision/vision-v2/{checkpoint.pt,calibrator.json}` read-only and saves immutable `artifacts/continual/snapshots/vision-v2-baseline/` (+ `.sha256` sidecars).
  - `prepare_continual_update(...)` (`hai continual prepare-update --dataset new-skill-v1`): orchestrates dataset build + replay buffer + baseline snapshot + initial `artifacts/continual/registry.json` (`active_id: "vision-v2-baseline"`).
  - `promote_candidate(...)` (refuses rejected candidates, verifies SHA-256 + canonical intactness) and `rollback_to_snapshot(target_id, ...)` (verifies target snapshot SHA-256, updates pointer atomically, records rollback event).

### `WS-3`: Candidate-Isolated Continual Trainer (`src/hai/continual/trainer.py`, lazy `torch`)
- Implement `train_continual_candidate(config_path, root, *, with_replay: bool, candidate_id: str | None = None, seed: int | None = None, epochs: int | None = None)`:
  - Loads verified `vision-v2-baseline` snapshot via `verify_and_load_checkpoint` (`weights_only=True`) without touching `artifacts/vision/vision-v2/`.
  - Initializes `ConvStemViT` from the verified snapshot weights; optionally caches detached snapshot weight tensors for the L2 anchor penalty (`anchor_lambda * sum((p - p0)**2)` when `with_replay=True`).
  - Trains either `--no-replay` (`replay_ratio = 0.0`, `anchor_lambda = 0.0`, pure `new-skill-v1/train.npz`) or `--with-replay` (`replay_ratio` balanced batches from `replay-buffer-train.npz` + `new-skill-v1/train.npz`, tuning/running across `seeds=[1337, 2027, 31415]`, selecting best seed on `validation_eval`).
  - Fits fresh `calibrator.json` strictly on disjoint old + new `validation_cal` splits, saves candidate `checkpoint.pt` + `.sha256`, `calibrator.json` + `.sha256`, and `metadata.json` under `artifacts/continual/candidates/<candidate_id>/`.

### `WS-4`: Anti-Forgetting Regression Gate, CLI, & Offline Tests (`src/hai/continual/regression.py`, `src/hai/continual/__init__.py`, `src/hai/cli/main.py`, `tests/unit/test_continual.py`)
- Implement `run_regression_gate(config_path, root, *, before_id: str, after_id: str, split: str = "validation", require_real_checkpoints: bool = False)`:
  - Resolves `BASELINE` (snapshot `vision-v2-baseline` or explicit ID) and `CANDIDATE` safely within `artifacts/continual/` with SHA-256 verification before loading.
  - Evaluates full old-task `fashion-mnist-v1` and new-skill `new-skill-v1` (`validation_eval` or frozen `TEST`), computes held-out `ECE`/`Brier`, latency, peak VRAM, `canonical_intact`, paired 95% bootstrap CIs (`seeds=[1337, 2027, 31415]`, `1,000` iterations), and enforces `ADR-0012` §4 tolerances (`promoted: bool`, `decision: "approve_candidate" | "reject_regression_exceeded"`).
  - Writes `artifacts/continual/reports/regression-{after_id}-{split}.json` + `.sha256`.
- Extend `src/hai/cli/main.py` with `hai continual` (`prepare-update`, `route-fact`, `train`, `rollback`) and `hai regression run`, keeping `torch` strictly lazy-imported.
- Write comprehensive offline unit tests in `tests/unit/test_continual.py`:
  - Pure-Python tests (no `torch`): memory-first factual routing vs skill routing + untrusted isolation + conflict linking + factual tombstoning rollback; `new-skill-v1` split isolation & SHA-256 verification; snapshot immutability + rejected-candidate promotion refusal + rollback pointer integrity; host CLI subprocess test (`hai continual prepare-update` + `hai continual route-fact` + `hai continual rollback` proving `'torch' not in sys.modules`).
  - Guarded PyTorch test (`pytest.importorskip("torch", exc_type=ImportError)`): end-to-end synthetic mini `vision-v2` baseline -> `--no-replay` regression caught & rejected -> `--with-replay` candidate approved -> rollback to baseline with `0.00` drift.

### `WS-5`: ROCm Container Execution, Reports, Registry, & `P30` Unlock
- Inside `docker compose run --rm hai`:
  1. `hai continual prepare-update --dataset new-skill-v1 --config configs/continual/vision-skill-v1.yaml`
  2. Run memory-first factual verification check (fact ingestion, conflict, validation, tombstoning rollback, `0` weight updates).
  3. `hai continual train --no-replay --dataset new-skill-v1 --config configs/continual/vision-skill-v1.yaml` and `hai regression run --before vision-v2-baseline --after vision-v2-cand-no-replay --split validation --config configs/continual/vision-skill-v1.yaml --require-real-checkpoints` (confirming forgetting triggers rejection on `validation_eval`).
  4. `hai continual train --with-replay --dataset new-skill-v1 --config configs/continual/vision-skill-v1.yaml` (tuning/selecting best seed on `validation_eval`) and `hai regression run --before vision-v2-baseline --after vision-v2-cand-replay --split validation --config configs/continual/vision-skill-v1.yaml --require-real-checkpoints`.
  5. Lock config, run single frozen `TEST` `hai regression run --split test --require-real-checkpoints` on BOTH `vision-v2-cand-no-replay` (confirm rejected!) and `vision-v2-cand-replay` (confirm approved!), execute `hai continual rollback --to vision-v2-baseline` and verify exact canonical SHA-256 + `0.00 pp` drift.
- Record evidence under `AGENTS.md` gate honesty:
  - Author `docs/experiment-reports/P29-continual-learning-YYYY-MM-DD.md` and `docs/model-cards/vision-v2-continual.md`.
  - Add `P29-CONTINUAL-LEARNING-V1` to `experiments/registry.yaml`.
  - Update `ADR-0012` (`Accepted — Executed`), `docs/status/phase-state.yaml` (`P29 -> passed`, `P30 -> ready`), `README.md`, `START_HERE.md`, `ARCHITECTURE.md`, `EVALUATION.md`, and `RESEARCH_PLAN.md`.

### `WS-6`: Offline CI Verification, Post-Edit `audit`, Two-Commit Provenance, & Push
1. Verify `make check`, `python3 scripts/verify-scaffold.py`, `python3 scripts/check-phase.py`, `sha256sum -c SHA256SUMS.txt --quiet`, `git diff --check`, `docker compose run --rm hai pytest -m 'not slow' -q`, and a fresh `/tmp/` clone offline CI test.
2. Run post-edit `audit` with exact `EXPECTED_FILES`.
3. Commit with two-commit provenance binding (`Commit 1`: code/configs/docs/tests; `Commit 2`: `git_commit`/`main_commit` in `experiments/registry.yaml` + refreshed `REPO_TREE.txt` & `SHA256SUMS.txt`), pass GitHub Actions `CI` on a temporary `ci/...` branch, fast-forward `origin/main`, confirm `CI` + `CodeQL` green on `main`, and delete the temporary branch.

---

## 3. Acceptance Gate Checklist (`ADR-0012` + `P29` Plan)

- [ ] `100%` of ordinary factual updates route through explicit `MemoryStore` + `GraphStore` (`0` neural weight updates, `0.00%` forgetting) with trust-level enforcement and tombstoning rollback.
- [ ] Naive `--no-replay` candidate exhibits old-task forgetting (`old_task_regression > 1.5 pp`) on frozen `TEST` and is rejected (`promoted: false`, `decision: "reject_regression_exceeded"`).
- [ ] Replay-protected `--with-replay` candidate achieves `>= +30.0 pp` new-skill gain on frozen `new-skill-v1` `TEST` (paired 95% CI `> 0`) while keeping old-task `fashion-mnist-v1` `TEST` regression `<= 1.5 pp` (`upper 95% CI <= 2.0 pp`) and `ece_regression <= 0.025` (`promoted: true`).
- [ ] Canonical `artifacts/vision/vision-v2/{checkpoint.pt,calibrator.json}` remain SHA-256 unchanged, and rollback to `vision-v2-baseline` restores exact baseline SHA-256 with `0.00 pp` drift.
- [ ] Host `make check` (including no-`torch` `hai continual` CLI checks), ROCm container `pytest -m 'not slow'`, fresh-clone offline CI, `SHA256SUMS.txt`, post-edit `audit`, and GitHub Actions `CI` + `CodeQL` all pass cleanly.

---

## 4. Ready-to-Paste Kickoff Prompt for Fresh `/plan` Session

```text
Follow AGENTS.md, docs/decisions/ADR-0012-continual-learning-and-regression-protection.md, and docs/phase-plans/P29-IMPLEMENTATION-PLAN.md strictly to implement and validate P29 (Continual learning and regression protection) and unlock P30.

1. Read the mandatory AGENTS.md authority files plus ADR-0012, P29-continual-learning-and-regression-protection.md, and P29-IMPLEMENTATION-PLAN.md first.
2. Preserve all frozen upstream assets listed in P29-IMPLEMENTATION-PLAN.md §0 (never write to `artifacts/vision/vision-v2/` or `data/processed/fashion-mnist-v1/`), keep pure-Python continual paths (`memory_first.py`, `dataset.py`, `registry.py`, and `hai continual prepare-update|route-fact|rollback`) free of eager `torch` imports so host/CI CPU tests pass cleanly, and do NOT modify protected verification anchor files (`Makefile`, `pyproject.toml`, `.github/workflows/ci.yml`, `scripts/verify-scaffold.py`, `scripts/check-phase.py`, `.agents/*`).
3. Spawn `audit` in `MODE: BASELINE`, then implement WS-1 through WS-4 with comprehensive offline unit + lazy-CLI + rollback tests in `tests/unit/test_continual.py` (guarding PyTorch tests with `pytest.importorskip("torch", exc_type=ImportError)`).
4. Once `make check` passes cleanly, execute WS-5 inside `docker compose run --rm hai`:
   - Prepare snapshot + `new-skill-v1` + `TRAIN` replay buffer via `hai continual prepare-update --dataset new-skill-v1 --config configs/continual/vision-skill-v1.yaml` and verify memory-first factual routing/rollback
   - Train `--no-replay` forgetting control and `--with-replay` candidate, tune/lock on `validation_eval`, run single frozen `--split test --require-real-checkpoints` `hai regression run` on BOTH (confirming `--no-replay` is rejected and `--with-replay` is approved within tolerance), and verify `hai continual rollback --to vision-v2-baseline`
5. Complete WS-6 honestly under ADR-0012 §4: author `docs/experiment-reports/P29-continual-learning-*.md` and `docs/model-cards/vision-v2-continual.md`, update `experiments/registry.yaml` and `docs/status/phase-state.yaml` (`P29 -> passed`, `P30 -> ready` only if all gates pass), sync README/START_HERE/ARCHITECTURE/EVALUATION/RESEARCH_PLAN/ADR-0012, regenerate `REPO_TREE.txt` & `SHA256SUMS.txt`, pass host + ROCm container + fresh-clone offline tests + post-edit `audit`, bind two-commit git provenance + pass GitHub Actions CI/CodeQL via a temporary `ci/...` branch before fast-forwarding `origin/main`, and clean up the temporary branch.
```
