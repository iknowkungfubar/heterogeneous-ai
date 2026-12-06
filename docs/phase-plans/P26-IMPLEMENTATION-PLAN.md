# `P26` Implementation Plan — World Model & Multi-Horizon Rollout Evaluation (`ADR-0009`)

**Authority:** `docs/decisions/ADR-0009-world-model-and-horizon-rollouts.md` (extends `MASTER_RUNBOOK.md` §10, `ADR-0003`, `ADR-0007`, `ADR-0008`, and `docs/phase-plans/P26-world-model.md`)  
**Scope:** Complete `P26` (`World model`, `state=ready`) cleanly in `src/hai/world/` with layout-disjoint deterministic `gridworld-v1` data, empirical baselines, scratch `GridWorldTransitionNet` (`world-model-v1`), controlled `LatentJEPAWorldModel` (`world-jepa-v1`) ablation, horizon `1, 2, 5, 10` rollout evaluation, and `provenance="simulation"` enforcement so `P27` (`Planning and counterfactual reasoning`) can legally unlock.  
**Verification Policy:** `.agents/rules/verification.md` (run `audit` in `MODE: BASELINE` before edits; run `make check`, `python3 scripts/verify-scaffold.py`, `sha256sum -c SHA256SUMS.txt --quiet`, and post-edit `audit` with exact `EXPECTED_FILES` before every commit).

---

## 0. Frozen Upstream Assets (DO NOT Retrain or Overwrite)

All Stage 1–3 assets enumerated in [`P25-IMPLEMENTATION-PLAN.md §0`](P25-IMPLEMENTATION-PLAN.md) plus the frozen `P25` unified routing artifacts remain untouched:

| Artifact | Purpose / Validated Metric | Exact SHA-256 |
| :--- | :--- | :--- |
| `artifacts/routers/router-v4/router.json` | Frozen `P25` multimodal router (`63.62%` `TEST`, `0.996` calls/req) | `52dd65b8b8da7f45dcd31d471a0f34538acebff1182c714ef34a6c16283dc77b` |
| `artifacts/calibration/calibrator-v4.json` | Held-out `speech-asr-v2` isotonic calibrator (`validation_cal`) | `de009297d85c9df0b85489172880b79b9e3594ac1ed8509a40ad912ea2ffe6ab` |
| `data/benchmarks/multimodal-routing-v1/manifest.json` | Frozen `P25` benchmark manifest (`source_overlap_with_train: false`) | `4de06e306d3cb5375e791addd2d5495d722520274ceedd8ff3011d6590ed7d76` |
| `artifacts/ablations/multimodal-routing-test.json` | Frozen `P25` `TEST` report (`P25-MULTIMODAL-ROUTER-V4`) | `36102edb66cd832cdbd580041dac7bd7fab197e353891e022faa76c84ecc6e3d` |

*(Zero external downloads are required for `P26`; `gridworld-v1` is deterministically generated offline.)*

---

## 1. Critical Pre-Flight Pitfalls & Guardrails

1. **Pitfall A — Protected Verification Anchors:**
   Zero edits to `Makefile`, `pyproject.toml`, `.github/workflows/ci.yml`, `scripts/verify-scaffold.py`, `scripts/check-phase.py`, or `.agents/*` are needed in `P26`. Leave all anchor files untouched so `audit` needs zero `APPROVED_ANCHOR_CHANGES`.
2. **Pitfall B — Host CLI Lazy-Import Discipline (`src/hai/cli/main.py` & `src/hai/world/`):**
   Keep `hai.world.gridworld` strictly pure Python + NumPy (zero `torch` imports!), and keep any PyTorch `hai.world.*` imports (`hai.world.model`, `hai.world.rollouts` neural loaders) deferred inside CLI command handlers in `src/hai/cli/main.py` so `hai world generate-gridworld-data` works on CPU hosts without ROCm `torch`.
3. **Pitfall C — Network-Free, Fresh-Clone Unit Tests:**
   `tests/unit/test_world.py` and GitHub Actions CI (`ubuntu-latest` without generated `data/world/` or `artifacts/world/`) must run completely offline using tiny `tmp_path` grids and `pytest.importorskip("torch", exc_type=ImportError)` guards on PyTorch tests.
4. **Pitfall D — Layout-Disjoint Integrity (`source_overlap_with_train == False`):**
   Split `TRAIN` (`512` maps), `VALIDATION` (`128` maps -> `64` `validation_cal` / `64` `validation_eval`), and `TEST` (`128` maps) strictly by canonical starting-layout hash so no `TEST` map appears in `TRAIN` or `VALIDATION`. Enforce deterministic `seed`-scoped trajectories and BFS solvability checks.
5. **Pitfall E — Simulation Provenance & Checksum Verification (`MASTER_RUNBOOK.md` §10):**
   Every predicted rollout step, reward/done estimate, and `WorldModelSimulator` / `WorldModelExpert` response MUST emit `provenance="simulation"` and verify model + calibrator SHA-256 sidecars before `weights_only=True` checkpoint loading (`verify_and_load_checkpoint`).
6. **Pitfall F — Manifest Discipline (`REPO_TREE.txt` & `SHA256SUMS.txt`):**
   Regenerate `REPO_TREE.txt` (`+ dir` / `- file` format) and `SHA256SUMS.txt` (excluding the 7 CI-excluded paths) after every file creation or edit.

---

## 2. Ordered Workstreams (`WS-1` through `WS-6`)

### `WS-1`: Deterministic `GridWorldEnv` & Layout-Disjoint `gridworld-v1` Generator (`src/hai/world/gridworld.py`, `configs/models/world.yaml`, `tests/unit/test_world.py`)
- Update `configs/models/world.yaml` (preserving `id: world-model-v1`, `environment: gridworld`, `initialization: random`, `objective: predict_next_state`, `metrics`) with concrete gridworld and training hyperparameters (`grid_size: 8`, `num_planes: 8`, `num_actions: 5`, `train_layouts: 512`, `validation_layouts: 128`, `test_layouts: 128`, `rollout_steps: 14`, `trajectories_per_layout: 6`, `seed: 1337`, `output_dir: artifacts/world/world-model-v1`, `data_dir: data/world/gridworld-v1`).
- Implement `src/hai/world/gridworld.py` (pure Python + NumPy, zero `torch`):
  - `PLANES = ("wall", "agent", "key", "locked_door", "box", "hazard", "goal", "has_key")`, `ACTIONS = ("stay", "up", "down", "left", "right")`.
  - `GridWorldEnv`: deterministic `reset()`, `step(action) -> (next_state, reward, done, info)`, canonical `layout_hash(state)`, `is_solvable_bfs(initial_state)`, and exact legality validator `validate_state_invariants(state)` (`1` agent cell, mutually exclusive wall vs agent/box/door/goal/hazard).
  - `generate_gridworld_dataset(config_path, root, overwrite=False)` and `verify_gridworld_dataset(config_path, root)`:
    - Generates BFS-solvable layouts deduplicated by `layout_hash`, enforcing `train_hashes.isdisjoint(val_hashes)` and `(train_hashes | val_hashes).isdisjoint(test_hashes)`.
    - Saves compact `.npz` split bundles (`allow_pickle=False`) under `data/world/gridworld-v1/` + SHA-256 `manifest.json` (`source_overlap_with_train: false`).
    - Excludes generated binaries via `.gitignore` (check `data/` ignore rules first; if `data/world/` isn't ignored cleanly, check `.gitignore`).

### `WS-2`: Empirical Baselines & Multi-Horizon Rollout Evaluator (`src/hai/world/rollouts.py`)
- Implement deterministic rollout metrics & empirical baselines (pure Python + NumPy for baselines + shared metrics so CPU CI tests run without `torch`):
  - Empirical baselines (same trajectory arrays, starting strictly from observed `s_0`):
    1. `copy-state`: identity persistence over horizons `1..10`;
    2. `naive-kinematics`: wall/object-blind agent movement (no door/box/hazard interaction);
    3. `linear-transition`: ridge-fitted (`TRAIN` transitions only) flattened `64*8 + 5 -> 64*8 + 2` linear rollout predictor with hard clipping/argmax projection per step.
  - Autoregressive multi-horizon evaluator (`evaluate_rollouts_on_split`) across `horizons = (1, 2, 5, 10)`:
    - Tracks `exact_state_acc@H`, `agent_pos_acc@H`, `agent_l1@H`, `object_acc@H`, `cell_error@H`, `reward_mae@H`, `done_acc@H`, `illegal_state_rate@H` at each horizon `H`;
    - Computes paired and marginal 95% bootstrap CIs (`seeds=[1337, 2027, 31415]`, `iterations=1000`) comparing the learned model vs `max(copy-state, naive-kinematics, linear-transition)` at every horizon;
    - Records per-step prediction confidence vs actual exact-match accuracy for held-out `ECE` / `Brier` calibration;
    - Tags every rollout record explicitly with `provenance: "simulation"` and `source_type: "world_model_prediction"`.

### `WS-3`: Scratch `GridWorldTransitionNet`, Controlled `LatentJEPAWorldModel`, Calibrator, & `P27` Interface (`src/hai/world/model.py`, `src/hai/world/simulator.py`, `configs/models/world-jepa.yaml`)
- Implement `src/hai/world/model.py`:
  - `GridWorldTransitionNet` (`world-model-v1`): scratch random-init 2D residual CNN (`GroupNorm`, `GELU`, FiLM action conditioning, `< 1.5M` params) predicting `[B, 8, 8, 8]` next-plane logits, scalar reward, and terminal `done` logit; trained on `TRAIN` trajectories with mixed 1-step + multi-step scheduled rollout loss (`1`–`4` steps) and `CosineAnnealingLR`.
  - Controlled latent/JEPA ablation `LatentJEPAWorldModel` (`configs/models/world-jepa.yaml`, `id: world-jepa-v1`, `artifacts/world/world-jepa-v1/`): spatial latent encoder `E_theta(s_t)`, EMA stop-gradient target encoder `E_bar`, action-conditioned latent residual predictor rolling out `z_hat_{t+k} = P_theta(z_hat_{t+k-1}, a_{t+k-1})`, plus decoder `D_theta(z_hat)` predicting grid planes/reward/done — trained jointly with stop-gradient latent prediction consistency + decoded multi-step transition loss so rollout drift at `H=1,2,5,10` can be compared apples-to-apples against `GridWorldTransitionNet`.
  - Held-out `validation_cal` rollout confidence calibrator (`calibrator.json` + `.sha256` via `hai.calibration.engine` isotonic/temperature/logistic selection) mapping predicted trajectory/step probabilities on unseen `validation_cal` layouts.
  - Persist `checkpoint.pt` + `.sha256`, `calibrator.json` + `.sha256`, and `metadata.json` (`initialization: "random"`, `parameter_count`, `peak_memory_bytes`, `elapsed_seconds`).
- Implement `src/hai/world/simulator.py` (and optionally register `WorldModelExpert` in `src/hai/experts/protocol.py`):
  - `WorldModelSimulator.load(artifact_dir)` verifying checkpoint + calibrator SHA-256 via `verify_and_load_checkpoint` before deserialization;
  - `.step(state, action)` and `.rollout(state, actions)` returning structured dataclasses/dicts with `next_state`, `reward`, `done`, `raw_confidence`, `calibrated_confidence`, `provenance="simulation"`, `source_type="world_model_prediction"`, `model_version`, and `checkpoint_sha256` ready for `P27` planners (`world-model-search`).

### `WS-4`: `P26` CLI Commands & Offline Unit Tests (`src/hai/cli/main.py`, `tests/unit/test_world.py`)
- Add `hai world` subparser in `src/hai/cli/main.py` matching `docs/phase-plans/P26-world-model.md`:
  - `hai world generate-gridworld-data` (`--config configs/models/world.yaml`, `--overwrite`) — pure Python/NumPy (`generate_gridworld_dataset`), runs cleanly on host without `torch`;
  - `hai world train --config configs/models/world.yaml` (supports `--config configs/models/world-jepa.yaml`) — lazy-imports `hai.world.model`;
  - `hai world evaluate-rollouts --horizons 1,2,5,10` (`--config`, `--jepa-config`, `--split validation|test`, `--require-real-checkpoints`) — lazy-imports `hai.world.rollouts` / `model`.
- Write `tests/unit/test_world.py`:
  - Pure-Python tests (run on host & CI without `torch`): `GridWorldEnv` wall/key/door/box/hazard/goal determinism, BFS solvability, layout-disjoint dataset generation/tamper detection in `tmp_path`, `copy-state`/`naive-kinematics`/`linear-transition` baseline rollouts, and CLI `hai world generate-gridworld-data` host execution.
  - PyTorch tests (guarded by `pytest.importorskip("torch", exc_type=ImportError)`): `GridWorldTransitionNet` and `LatentJEPAWorldModel` tiny forward/train/checkpoint round-trip, `WorldModelSimulator` `verify_and_load_checkpoint` tamper failure, and `provenance == "simulation"` enforcement.

### `WS-5`: ROCm Container Execution, Controlled JEPA Selection, Provenance, & `P27` Unlock
- Generate `gridworld-v1` offline (`hai world generate-gridworld-data`).
- Inside `docker compose run --rm hai`, execute cleanly:
  1. `hai world train --config configs/models/world.yaml` (`world-model-v1`)
  2. `hai world train --config configs/models/world-jepa.yaml` (`world-jepa-v1` controlled ablation)
  3. `hai world evaluate-rollouts --config configs/models/world.yaml --jepa-config configs/models/world-jepa.yaml --horizons 1,2,5,10 --split validation`
  4. Select the winning retained variant strictly from `VALIDATION` (`validation_eval`) horizon metrics, then execute the single frozen `TEST` pass (`--split test --require-real-checkpoints`).
- Apply `AGENTS.md` gate honesty:
  - Author `docs/model-cards/world-model-v1.md` and `docs/experiment-reports/P26-world-model-YYYY-MM-DD.md` (recording both `world-model-v1` and `world-jepa-v1` across horizons `1, 2, 5, 10`, plus `copy-state`, `naive-kinematics`, and `linear-transition`).
  - Add `P26-WORLD-MODEL-V1` (and `P26-WORLD-JEPA-V1`) entries in `experiments/registry.yaml`.
  - Only if every `ADR-0009` §5 gate passes on frozen `TEST`, promote `P26 -> passed` and `P27 -> ready` in `docs/status/phase-state.yaml`, update `ADR-0009` status (`Accepted — Executed`), and sync `README.md`, `START_HERE.md`, `ARCHITECTURE.md`, `EVALUATION.md`, and `RESEARCH_PLAN.md`.

### `WS-6`: Offline CI Check, Post-Edit `audit`, Two-Commit Provenance, & Push
1. Verify `make check`, `python3 scripts/verify-scaffold.py`, `python3 scripts/check-phase.py`, `sha256sum -c SHA256SUMS.txt --quiet`, `git diff --check`, `docker compose run --rm hai pytest -m 'not slow' -q`, and a fresh `/tmp/` git clone offline CI run.
2. Run post-edit `audit` with exact `EXPECTED_FILES`.
3. Commit with two-commit provenance binding (`Commit 1`: implementation/configs/docs/tests; `Commit 2`: `git_commit`/`main_commit` in `experiments/registry.yaml` + refreshed `REPO_TREE.txt` & `SHA256SUMS.txt`), pass GitHub Actions `CI` on a temporary `ci/...` branch before fast-forwarding `origin/main`, confirm `CI` + `CodeQL` green on `main`, and delete the temporary branch.

---

## 3. Acceptance Gate Checklist (`ADR-0009` + `P26` Plan)

- [ ] `gridworld-v1` verified strictly layout-disjoint (`source_overlap_with_train == False`, BFS-solvable) across `TRAIN` (`512`), `VALIDATION` (`128`: `64` cal / `64` eval), and frozen `TEST` (`128`).
- [ ] Retained world model beats empirical `copy-state`, `naive-kinematics`, and `linear-transition` baselines at every horizon `H ∈ {1, 2, 5, 10}` on `exact_state_acc@H` (paired 95% bootstrap CI `> 0`) and `cell_error@H`.
- [ ] Frozen `TEST` meets `exact_state_acc@1 >= 95%`, `exact_state_acc@10 >= 80%`, and `illegal_state_rate@1 < 1%`.
- [ ] Controlled latent/JEPA ablation (`world-jepa-v1`) compared fairly at `H ∈ {1, 2, 5, 10}` and retained/retired honestly based on measured rollout performance.
- [ ] `100%` of predicted outputs enforce `provenance == "simulation"` and SHA-256 checkpoint verification; held-out `ECE`/`Brier`, latency, and peak ROCm VRAM recorded.
- [ ] Host `make check`, ROCm container `pytest -m 'not slow'`, fresh-clone offline CI, `SHA256SUMS.txt`, post-edit `audit`, and GitHub Actions `CI` + `CodeQL` all pass cleanly.

---

## 4. Ready-to-Paste Kickoff Prompt for Fresh `/plan` Session

```text
Follow AGENTS.md, docs/decisions/ADR-0009-world-model-and-horizon-rollouts.md, and docs/phase-plans/P26-IMPLEMENTATION-PLAN.md strictly to implement and validate P26 (World model) and unlock P27.

1. Read the mandatory AGENTS.md authority files plus ADR-0009, P26-world-model.md, and P26-IMPLEMENTATION-PLAN.md first.
2. Preserve all frozen Stage 1–3 and P25 assets listed in P26-IMPLEMENTATION-PLAN.md §0 / P25-IMPLEMENTATION-PLAN.md §0, keep pure-Python CLI paths (`hai world generate-gridworld-data`, `hai data verify`) free of eager torch imports, and do NOT modify protected verification anchor files (`Makefile`, `pyproject.toml`, `.github/workflows/ci.yml`, `scripts/verify-scaffold.py`, `scripts/check-phase.py`, `.agents/*`).
3. Spawn `audit` in `MODE: BASELINE`, then implement WS-1 through WS-4 with network-free unit tests in `tests/unit/test_world.py` (synthetic tmp_path fixtures, guarding torch tests with `pytest.importorskip("torch", exc_type=ImportError)`).
4. Once `make check` passes cleanly, execute WS-5:
   - Generate layout-disjoint `gridworld-v1` offline (`hai world generate-gridworld-data`)
   - Inside `docker compose run --rm hai`, train `world-model-v1` (`configs/models/world.yaml`) and controlled `world-jepa-v1` (`configs/models/world-jepa.yaml`), evaluate `validation` rollouts at horizons `1,2,5,10`, lock the retained variant on `VALIDATION`, and run the single frozen `TEST` rollout evaluation (`--split test --require-real-checkpoints`)
5. Complete WS-6: author `docs/model-cards/world-model-v1.md` and `docs/experiment-reports/P26-world-model-*.md`, update `experiments/registry.yaml` and `docs/status/phase-state.yaml` honestly (`P26 -> passed`, `P27 -> ready` only if every ADR-0009 gate passes; otherwise `passed-negative-result` and remediate), update README/START_HERE/ARCHITECTURE/EVALUATION/RESEARCH_PLAN/ADR-0009, regenerate `REPO_TREE.txt` & `SHA256SUMS.txt`, pass host + ROCm container + fresh-clone offline tests + post-edit `audit`, bind two-commit git provenance + pass GitHub Actions CI/CodeQL via a temporary `ci/...` branch before fast-forwarding `origin/main`, and clean up the temporary branch.
```
