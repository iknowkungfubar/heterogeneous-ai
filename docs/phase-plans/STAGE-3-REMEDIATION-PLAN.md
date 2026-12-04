# Stage 3 Remediation Plan (`ADR-0007`)

**Authority:** `docs/decisions/ADR-0007-stage-3-graph-and-multimodal-remediation.md` (extends `ADR-0003` and `ADR-0005`)  
**Scope:** Remediate the six remaining `passed-smoke-only` phases (`P18`, `P20`, `P21`, `P22`, `P23`, `P24`) to genuine held-out evaluations and `ExpertAdapter` contracts so `P25` (`Unified multimodal router and expert orchestration`) can legally unlock.  
**Verification Policy:** `.agents/rules/verification.md` (run `audit` in `MODE: BASELINE` before edits; run `make check`, `python3 scripts/verify-scaffold.py`, `sha256sum -c SHA256SUMS.txt --quiet`, and post-edit `audit` with exact `EXPECTED_FILES` before every commit).

---

## 0. Frozen Stage 1–2B Validated Assets (DO NOT Retrain or Overwrite)

Reuse these SHA-256-verified artifacts without retraining:

| Artifact | Purpose / Validated Metric | Exact SHA-256 |
| :--- | :--- | :--- |
| `artifacts/wtable/tinystories-v2/tables.npz` | `WTBL-0001` (`1,323,262` B, `18` ch, `80,000` `TRAIN` stories) | `67305db570b1f947ef5ca7550a7247deb62ec245d72c4fba983c6ce127af6600` |
| `artifacts/tokenizers/bpe-8192-v1/tokenizer.json` | Scratch BPE tokenizer (`8,192` vocab from `TRAIN`) | `5186f3747fbd6f944ad4e62b09a624c6f2019734260057e348dcdf096da9d4d2` |
| `artifacts/checkpoints/TMLA-0001/checkpoint.pt` | `TMLA-0001` (`28.45M` Transformer-MLA, full-val `ppl=33.26`) | `2ed2e69f8c5e210c33feeecdd5527ebc5055b909446844aca4824c76be84bcfa` |
| `artifacts/checkpoints/MSSD-0001/checkpoint.pt` | `MSSD-0001` (`33.66M` Mamba-2 SSD, full-val `ppl=21.04`) | `eaab17617e3181eee14701d87e197f6f3cb3056aabb1931c7415e0e78ec7729a` |
| `artifacts/checkpoints/HYBR-0001/checkpoint.pt` | `HYBR-0001` (`34.37M` 8:1 + FactorEngram + `wtable`, `ppl=19.60`) | `48df15140b4e411ee7bad8cbf606ed33f13ebd8f457b1d18a42e1b5717777f5d` |
| `artifacts/checkpoints/HYBR-0001-FORMAL-SFT/checkpoint.pt` | `HYBR-0001-FORMAL-SFT` (`84.38%` `word_problems` `TEST` formalizer) | `bfe5098365773eedaeed94cfe8ebf01e9603195a55951f2c1d728aafe44e3a1a` |
| `data/manifests/core-objective-v3.yaml` | Frozen `core-objective-v3` (`2,304`/`576`/`576`) | `a60ffa295935116ea2aacd892b4640ca36ae9c235bdff61a4d9185294adba660` |
| `artifacts/routers/router-v3/router.json` | Leakage-free `router-v3` (`1.222` calls/req) | `d1689706ccde16eae7decabf33d9eb42864bcf07ebc8d7d11b5bb038d793516b` |
| `artifacts/calibration/calibrator-v3.json` | Per-specialist isotonic `calibrator-v3` | `80fecc50a8d11468bb70662056a17f0a7b43f9fd4a0979e63bf622a8dcf7b161` |
| `artifacts/ablations/core-m2-v3.json` | Frozen M2-v3 ablation (`96.88%` `TEST`, `ECE=0.0233`) | `5446b8ca9292946b3233761429061b6fcc5158c95d11a1da0f746c6a9f6004a9` |

---

## 1. Critical Pre-Flight Pitfalls & Guardrails

1. **Pitfall A — Protected Verification Anchors:**
   Zero edits to `Makefile`, `pyproject.toml`, `.github/workflows/ci.yml`, `scripts/verify-scaffold.py`, `scripts/check-phase.py`, or `.agents/*` are required in Stage 3. Leave all anchor files untouched so `audit` needs no `APPROVED_ANCHOR_CHANGES`.
2. **Pitfall B — Non-Destructive `*-v2` Coexistence:**
   Preserve all v1 configs (`gnn.yaml`, `vision.yaml`, `multimodal.yaml`, `fusion.yaml`, `audio.yaml`), functions, and unit tests intact so historical smoke behavior stays testable. Add `*-v2.yaml` configs and clean `v2` code paths/CLI flags rather than breaking v1 schemas.
3. **Pitfall C — Container Network vs Offline ROCm Execution:**
   The default Docker bridge network on this host cannot reach `pypi.org`, `raw.githubusercontent.com`, or `codeload.github.com` (`[Errno 101] Network is unreachable`). Run the two authorized dataset fetches on the host (`PYTHONPATH=src python3 -m hai.cli.main ...`) or via `docker run --rm --network=host ...`, and run all GPU training, verification, and `pytest -m 'not slow'` offline inside `docker compose run --rm hai ...`.
4. **Pitfall D — Network-Free, Fresh-Clone Unit Tests:**
   `tests/unit/` and CI (`ubuntu-latest` with zero ignored `data/raw/` or `artifacts/`) must NEVER hit external URLs or assume downloaded Fashion-MNIST / FSDD files exist. Every Stage 3 unit test must construct tiny synthetic IDX/WAV/graph fixtures inside `tmp_path` and guard `torch` imports with `pytest.importorskip("torch", exc_type=ImportError)`.
5. **Pitfall E — Checksum & Tree Manifest Discipline (`REPO_TREE.txt` & `SHA256SUMS.txt`):**
   - Preserve the indented `+ dir` / `- file` tree format in `REPO_TREE.txt`.
   - Preserve the CI exclusion list in `SHA256SUMS.txt` (`REPRODUCIBILITY.md`): exclude `{"REPO_TREE.txt", "SHA256SUMS.txt", "requirements.lock.txt", "requirements.in", "pyproject.toml", ".github/dependabot.yml", ".github/workflows/ci.yml"}` so Dependabot PRs never trigger checksum false positives.
   ```python
   import hashlib, subprocess
   from pathlib import Path

   files = sorted(
       f
       for f in subprocess.check_output(
           ["git", "ls-files", "-c", "-o", "--exclude-standard"], text=True
       ).splitlines()
       if f and f not in {"REPO_TREE.txt", "SHA256SUMS.txt"} and Path(f).is_file()
   )
   tree = {}
   for rel in files:
       cur = tree
       for d in rel.split("/")[:-1]:
           cur = cur.setdefault(d, {})
       cur[rel.split("/")[-1]] = None
   lines = []
   def emit(node, depth=0):
       for name in sorted(node):
           val = node[name]
           lines.append(f"{'  ' * depth}{'-' if val is None else '+'} {name}")
           if val is not None:
               emit(val, depth + 1)
   emit(tree)
   Path("REPO_TREE.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

   sha_excluded = {
       "REPO_TREE.txt", "SHA256SUMS.txt", "requirements.lock.txt",
       "requirements.in", "pyproject.toml", ".github/dependabot.yml",
       ".github/workflows/ci.yml",
   }
   Path("SHA256SUMS.txt").write_text(
       "\n".join(
           f"{hashlib.sha256(Path(f).read_bytes()).hexdigest()}  {f}"
           for f in files if f not in sha_excluded
       ) + "\n",
       encoding="utf-8",
   )
   ```

---

## 2. Ordered Workstreams (`WS-1` through `WS-6`)

### `WS-1`: `P18-v2` Inductive Multi-Graph Relational GNN (`src/hai/models/gnn.py`, `configs/models/gnn-v2.yaml`, `tests/unit/test_gnn.py`)
- Add `id: gnn-v2` schema (`configs/models/gnn-v2.yaml`, `output_dir: artifacts/gnn/gnn-v2`, `task_type: inductive_relational`, `seeds: [1337, 2027, 31415]`, `train_graphs: 512`, `validation_graphs: 128`, `test_graphs: 128`, `nodes_per_graph: [16, 24]`, `feature_dim: 16`, `classes: 4`).
- Construct inductive disjoint graphs where node labels depend on a 2-hop cross-attribute interaction between `x[v]` and aggregated neighbor vectors across 1-hop and 2-hop edges (with controlled label noise), so neither attribute-blind topology heuristics nor featureless node MLPs solve the task alone.
- Implement:
  - `RelationalGNN` (2–3 residual message-passing layers with LayerNorm/ReLU, explicit `random` initialization).
  - Empirical `TopologyOnlyGNN` (uses ones/constant node features), `FeatureOnlyMLP` (evaluated strictly on the requested `split`, fixing v1's `graph["validation"]` bug), `majority_baseline`, and `random_baseline` evaluated on `split in {"validation", "test"}`.
  - Multi-seed training + `1,000`-iteration percentile-95% bootstrap CIs (`compare_gnn` for `gnn-v2`).
- **Acceptance Gate:** `RelationalGNN` must beat `max(random, majority, topology_only, feature_mlp)` on `VALIDATION` and frozen `TEST` with non-overlapping 95% CIs (else record `P18` as `passed-negative-result` cleanly).

### `WS-2`: Governed Vision & Audio Dataset Ingestion (`src/hai/data/pipeline.py`, `configs/datasets/{fashion-mnist-v1,fsdd-v1}.yaml`, `docs/dataset-cards/`)
- Extend `src/hai/data/pipeline.py` (preserving existing TinyStories allowlist checks and `0444` / `validate_archive` controls) to support explicit allowlisted configs:
  1. **`configs/datasets/fashion-mnist-v1.yaml` (`id: fashion-mnist-v1`):**
     - Source: `zalandoresearch/fashion-mnist`, `source_revision: b2617bb6d3ffa2e429640350f613e3291e10b141`, license `MIT`, HTTPS files under `https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/b2617bb6d3ffa2e429640350f613e3291e10b141/data/fashion/`.
     - Normalize IDX3/IDX1 into governed manifest `data/manifests/fashion-mnist-v1.yaml` (`54,000` `TRAIN`, `6,000` `VALIDATION` -> `3,000` `validation_cal` + `3,000` `validation_eval`, `10,000` frozen canonical `TEST`) + `docs/dataset-cards/fashion-mnist-v1.md`.
  2. **`configs/datasets/fsdd-v1.yaml` (`id: fsdd-v1`):**
     - Source: `Jakobovski/free-spoken-digit-dataset`, `source_revision: d6938f9bf1545aa66d8489fc9f1385a7abd64282` (`v1.0.10`), license `CC-BY-SA-4.0`, tarball `https://codeload.github.com/Jakobovski/free-spoken-digit-dataset/tar.gz/d6938f9bf1545aa66d8489fc9f1385a7abd64282` validated via `validate_archive` prior to extracting `recordings/*.wav`.
     - Partition strictly by speaker (`TRAIN`: `george`, `jackson`, `lucas`, `theo` [`2,000`]; `VALIDATION`: `nicolas` [`500`]; `TEST`: `yweweler` [`500`]; `source_overlap_with_train == False`) -> `data/manifests/fsdd-v1.yaml` + `docs/dataset-cards/fsdd-v1.md`.
- Keep all unit tests (`tests/unit/test_data_pipeline.py`) offline using synthetic mini IDX/WAV archives in `tmp_path`.

### `WS-3`: `P20-v2`–`P22-v2` Real Vision, Scene Alignment, & Empirical VQA (`src/hai/models/{vision,multimodal,fusion}.py`)
- **`P20-v2` (`configs/models/vision-v2.yaml`, `output_dir: artifacts/vision/vision-v2`):**
  - Scratch `ConvStemViT` (`< 2M` params, Pre-LN, random init, train-only crop/flip augmentation) trained on `fashion-mnist-v1` `TRAIN`.
  - Report held-out accuracy, loss, `LinearPixelProbe` accuracy, majority/random baselines, validation-calibrated `ECE`/`Brier`, images/sec, and peak ROCm VRAM. Gate: beats `LinearPixelProbe` and achieves `>= 85%` on frozen `TEST`.
- **`P21-v2` (`configs/models/multimodal-v2.yaml`, `output_dir: artifacts/multimodal/image-text-v2`):**
  - Deterministic split-isolated `2x2` (`56x56`) Fashion-MNIST scenes paired with varied natural-language spatial descriptions encoded via `bpe-8192-v1`.
  - Scratch dual-encoder InfoNCE evaluated by **exact scene-instance** `Recall@1/5/10` and `MRR` over `>= 1,000` held-out scenes (`image-to-text` and `text-to-image` vs empirical random ranking).
- **`P22-v2` (`configs/models/fusion-v2.yaml`, `output_dir: artifacts/multimodal/fusion-v2`):**
  - Balanced multi-class VQA (`visual-objective-v2`) over split-isolated `2x2` scenes (quadrant garment class, target quadrant localization, balanced `50/50` comparison).
  - Evaluate `projection` and `cross-attention` against **empirically trained** `image-only` (masked text), `text-only` (masked image), `majority-class`, and `random` baselines (zero hardcoded constants). Gate: retained fusion beats `max(image-only, text-only)` with statistical margin on `TEST`.

### `WS-4`: `P23-v2`–`P24-v2` Log-Mel Audio, Utterance Alignment, & Variable-Length CTC ASR (`src/hai/models/{audio,speech}.py`)
- **`P23-v2` (`configs/models/audio-v2.yaml`, `output_dir: artifacts/audio/audio-v2`):**
  - Implement pure-PyTorch `LogMelFrontend` (`torch.stft`, `40` Mel bins, `8 kHz`) and scratch `AudioConformerTiny` / 2D Conv-Residual encoder (`< 2M` params, train-only SpecAugment).
  - Evaluate speaker-disjoint digit classification on `VALIDATION` (`nicolas`) and frozen `TEST` (`yweweler`) against empirical `random`, `majority`, and `LinearAudioProbe` (mean-pooled log-Mel linear probe) baselines.
- **`P24-v2` (`configs/models/audio-v2.yaml`, `output_dir: artifacts/audio/audio-v2`):**
  - Deterministically concatenate `2–5` same-split speaker WAVs with randomized `40–120 ms` silence gaps (`TRAIN`: `1,200` utterances from train speakers; `VALIDATION`: `256` from `nicolas`; `TEST`: `256` from `yweweler`; `source_overlap_with_train == False`).
  - **CTC ASR:** Scratch `CTCAudioEncoder` + linear head over `{"0".."9", " ", "<blank>"}` trained with `nn.CTCLoss` + greedy CTC decoder; report sequence `WER`, `CER`, and exact-sequence accuracy vs empirical blank/majority baselines.
  - **Sequence Alignment:** Dual encoder mapping variable-length spoken utterances and `bpe-8192-v1` transcripts (`"zero five two"`, etc.) scored by **exact utterance-instance** `Recall@1/5/10` and `MRR`.

### `WS-5`: `ExpertAdapter` Implementations & CLI Integration (`src/hai/experts/protocol.py`, `src/hai/cli/main.py`)
- Implement SHA-256-verified (`verify_and_load_checkpoint`) adapters in `src/hai/experts/protocol.py`: `GraphNeuralExpert`, `VisionExpert`, `VisualReasoningExpert`, `AudioExpert`, and `SpeechASRExpert`, with explicit resource metadata (`active_params`, latency, calibrated confidence) and graceful structured error returns on missing/malformed inputs.
- Extend `hai` CLI flags cleanly to accept `-v2` configs (preserving existing CLI commands and `log_cli_run` tracking).

### `WS-6`: Container Verification, Cards/Reports, `P25` Unlock, & Two-Commit Git Provenance
1. Verify CPU tests (`make check`, `python3 scripts/verify-scaffold.py`, `audit`) pass offline in a fresh clone without ignored artifacts.
2. Execute the governed downloads (`fashion-mnist-v1` `~29.5 MiB`, `fsdd-v1` `~15 MiB`) once approved, then run all `P18-v2` and `P20-v2`–`P24-v2` training + validation + frozen `TEST` runs inside `docker compose run --rm hai ...` (logging to MLflow cleanly and keeping `<= 16 GB` VRAM).
3. Author dataset cards (`docs/dataset-cards/fashion-mnist-v1.md`, `fsdd-v1.md`), model cards (`docs/model-cards/{gnn-v2,vision-v2,visual-fusion-v2,audio-v2,speech-ctc-v2}.md`), experiment reports (`docs/experiment-reports/P{18,20,21,22,23,24}-v2-*.md`), and `experiments/registry.yaml` entries.
4. Update `docs/status/phase-state.yaml`: promote `P18`, `P20`–`P24` based strictly on empirical gate results (`passed` or `passed-negative-result`), and when all six are resolved, set `P25` to `ready` (`current_phase: P25`, clearing Stage 3 remediation block).
5. Regenerate `REPO_TREE.txt` & `SHA256SUMS.txt` per `§1 Pitfall E`, execute the two-commit provenance sequence (`Commit 1`: code/docs/manifests; `Commit 2`: `git_commit` + `main_commit` binding in `experiments/registry.yaml` + refreshed `SHA256SUMS.txt`), pass GitHub Actions CI (`"unit"`), and push cleanly to `origin/main`.

---

## 3. Ready-to-Paste Kickoff Prompt for Fresh `/plan` Session

```text
Follow AGENTS.md, docs/decisions/ADR-0007-stage-3-graph-and-multimodal-remediation.md, and docs/phase-plans/STAGE-3-REMEDIATION-PLAN.md strictly to remediate P18 and P20–P24 and unlock P25.

1. Read the mandatory AGENTS.md authority files plus ADR-0007 and STAGE-3-REMEDIATION-PLAN.md first.
2. Preserve all frozen Stage 1–2B assets listed in STAGE-3-REMEDIATION-PLAN.md §0, preserve all v1 configs/tests intact, and do NOT modify protected verification anchor files (`Makefile`, `pyproject.toml`, `.github/workflows/ci.yml`, `scripts/verify-scaffold.py`, `scripts/check-phase.py`, `.agents/*`).
3. Run `audit` in `MODE: BASELINE`, then execute WS-1 through WS-5 with clean, network-free unit tests in `tests/unit/` (using synthetic temp-dir fixtures guarded by `pytest.importorskip("torch", exc_type=ImportError)`).
4. Once `make check` and `audit` pass cleanly, you are explicitly authorized to:
   - Fetch the two pinned open-license datasets (~29.45 MiB MIT Fashion-MNIST @ `b2617bb6d3ffa2e429640350f613e3291e10b141` and ~15 MiB CC-BY-SA-4.0 FSDD v1.0.10 @ `d6938f9bf1545aa66d8489fc9f1385a7abd64282`) using host Python or `--network=host` (note §1 Pitfall C).
   - Run the short ROCm container test suite (`docker compose run --rm hai pytest -m 'not slow' -q`) and execute the P18-v2 and P20-v2–P24-v2 training, calibration, empirical baseline, and frozen TEST evaluations inside `docker compose run --rm hai`.
5. Complete WS-6: author the dataset cards, model cards, and P18-v2 / P20-v2–P24-v2 experiment reports, update `docs/status/phase-state.yaml` honestly (unlocking `P25` to `ready` once all six pass or retire cleanly), regenerate `REPO_TREE.txt` & `SHA256SUMS.txt` per §1 Pitfall E, run the two-commit git provenance sequence + CI verification, and leave `origin/main` clean.
```
