# `P25` Implementation Plan — Unified Multimodal Router & Orchestration (`ADR-0008`)

**Authority:** `docs/decisions/ADR-0008-unified-multimodal-routing-and-orchestration.md` (extends `ADR-0003`, `ADR-0005`, `ADR-0006`, `ADR-0007`, and `docs/phase-plans/P25-unified-multimodal-router-and-expert-orchestration.md`)  
**Scope:** Complete `P25` (`Unified multimodal router and expert orchestration`, `state=ready`) to unify all `11` verified specialists (`core_experts` + `stage3_experts`) under a leakage-free, cost-aware multimodal router (`router-v4`) and structured fault-isolation harness so `P26` (`World model`) can legally unlock.  
**Verification Policy:** `.agents/rules/verification.md` (run `audit` in `MODE: BASELINE` before edits; run `make check`, `python3 scripts/verify-scaffold.py`, `sha256sum -c SHA256SUMS.txt --quiet`, and post-edit `audit` with exact `EXPECTED_FILES` before every commit).

---

## 0. Frozen Stage 1–3 Validated Assets (DO NOT Retrain or Overwrite)

Reuse these SHA-256-verified artifacts as read-only inputs:

| Artifact | Purpose / Validated Metric | Exact SHA-256 |
| :--- | :--- | :--- |
| `artifacts/wtable/tinystories-v2/tables.npz` | `WTBL-0001` (`1,323,262` B, `18` ch, `80,000` `TRAIN` stories) | `67305db570b1f947ef5ca7550a7247deb62ec245d72c4fba983c6ce127af6600` |
| `artifacts/tokenizers/bpe-8192-v1/tokenizer.json` | Scratch BPE tokenizer (`8,192` vocab from `TRAIN`) | `5186f3747fbd6f944ad4e62b09a624c6f2019734260057e348dcdf096da9d4d2` |
| `artifacts/checkpoints/TMLA-0001/checkpoint.pt` | `TMLA-0001` (`28.45M` Transformer-MLA, full-val `ppl=33.26`) | `2ed2e69f8c5e210c33feeecdd5527ebc5055b909446844aca4824c76be84bcfa` |
| `artifacts/checkpoints/MSSD-0001/checkpoint.pt` | `MSSD-0001` (`33.66M` Mamba-2 SSD, full-val `ppl=21.04`) | `eaab17617e3181eee14701d87e197f6f3cb3056aabb1931c7415e0e78ec7729a` |
| `artifacts/checkpoints/HYBR-0001/checkpoint.pt` | `HYBR-0001` (`34.37M` 8:1 + FactorEngram + `wtable`, `ppl=19.60`) | `48df15140b4e411ee7bad8cbf606ed33f13ebd8f457b1d18a42e1b5717777f5d` |
| `artifacts/checkpoints/HYBR-0001-FORMAL-SFT/checkpoint.pt` | `HYBR-0001-FORMAL-SFT` (`84.38%` `word_problems` `TEST` formalizer) | `bfe5098365773eedaeed94cfe8ebf01e9603195a55951f2c1d728aafe44e3a1a` |
| `data/manifests/core-objective-v3.yaml` | Frozen `core-objective-v3` (`2,304` / `576` / `576`) | `a60ffa295935116ea2aacd892b4640ca36ae9c235bdff61a4d9185294adba660` |
| `artifacts/routers/router-v3/router.json` | Leakage-free `router-v3` (`1.222` calls/req on `M2-v3`) | `d1689706ccde16eae7decabf33d9eb42864bcf07ebc8d7d11b5bb038d793516b` |
| `artifacts/calibration/calibrator-v3.json` | Per-specialist isotonic `calibrator-v3` (`ECE = 0.0233`) | `80fecc50a8d11468bb70662056a17f0a7b43f9fd4a0979e63bf622a8dcf7b161` |
| `artifacts/ablations/core-m2-v3.json` | Frozen M2-v3 ablation (`96.88%` `TEST`) | `5446b8ca9292946b3233761429061b6fcc5158c95d11a1da0f746c6a9f6004a9` |
| `artifacts/gnn/gnn-v2/model.pt` | `P18-v2` `RelationalGNN` (`51,524` params, `56.01%` `TEST`) | `426448bb81cb266c16425022a7a357076aa4f5407cec1bcc1a443307c15c7cd4` |
| `artifacts/gnn/gnn-v2/calibrator.json` | `gnn-v2` isotonic calibrator (`ECE = 0.0314` `TEST`) | `94ade9aa170fd12eedec0aec1e7a7959f55541f315a6fa8e9dd7a32518eafd2d` |
| `artifacts/vision/vision-v2/checkpoint.pt` | `P20-v2` `ConvStemViT` (`589,802` params, `90.20%` `TEST`) | `eef117a99c4e37b6dd6f8e8503202be8bec88f57b892161febd94c246eb204c8` |
| `artifacts/vision/vision-v2/calibrator.json` | `vision-v2` temperature calibrator (`ECE = 0.0099` `TEST`) | `256967f1450c331b0d8ed7798ab44de399d9be9638c0a9d4192cc87ac08d4987` |
| `artifacts/multimodal/image-text-v2/checkpoint.pt` | `P21-v2` `SceneImageTextModel` (`1,831,105` params) | `22f004df2809ab1724a7ad66b1b1d787129c998870823de027889fc07071f0dc` |
| `artifacts/multimodal/fusion-v2/projection/checkpoint.pt` | `P22-v2` retained `FusionModelV2` (`1,916,752` params, `40.13%` `TEST`) | `c9adc970262cf94480a2642ef081b87e4757a31e765c9e85955c02169a3fdc62` |
| `artifacts/multimodal/fusion-v2/projection/calibrator.json` | `visual-fusion-v2` temperature calibrator (`ECE = 0.0239` `TEST`) | `bceba4cb4a42a7fa4470a674d0c31848bc7f2d20efced2166273f046872153a5` |
| `artifacts/audio/audio-v2/checkpoint.pt` | `P23-v2` `AudioConformerTiny` (`803,946` params, `84.00%` `TEST`) | `b4f3392c9a4802d6b96ddfa45e019832ea7b28b9eba57f218ed9d2e6c707b978` |
| `artifacts/audio/audio-v2/calibrator.json` | `audio-v2` isotonic calibrator (`ECE = 0.0716` `TEST`) | `8f7e197e7aee6f2e92c39f47057be8670a0749dcabb3eec1b842c4d605d06638` |
| `artifacts/audio/audio-v2/asr/checkpoint.pt` | `P24-v2` `CTCAudioASR` (`802,924` params, `23.80%` `WER` `TEST`) | `586ca31fdef259b61a46fe75bcdf2d7839a7afb8ffb07773d5ed6690d480e6e6` |
| `artifacts/audio/audio-v2/alignment/checkpoint.pt` | `P24-v2` `SpeechTextAlignmentV2` (`1,934,177` params) | `8d1cd19d37519b880bb3f29dbcdf2e5d0ac7f2b128871e580ef6eff918ac5b57` |
| `data/manifests/fashion-mnist-v1.yaml` | `MIT` Fashion-MNIST (`54k` / `6k` / `10k` frozen `TEST`) | `2338fd57e26b3a7f74b6f33433368880ff836f216198c656667d1d2c391bcec5` |
| `data/manifests/fsdd-v1.yaml` | `CC-BY-SA-4.0` FSDD (`source_overlap_with_train: false`) | `f218522c5d45d14def4c40847b7f723cd95b3780bb0101aded713001abd52749` |

*(No external downloads are needed for `P25`; all raw and processed datasets are already local and verified.)*

---

## 1. Critical Pre-Flight Pitfalls & Guardrails

1. **Pitfall A — Protected Verification Anchors:**
   Zero edits to `Makefile`, `pyproject.toml`, `.github/workflows/ci.yml`, `scripts/verify-scaffold.py`, `scripts/check-phase.py`, or `.agents/*` are required in `P25`. Leave all anchor files untouched so `audit` requires zero `APPROVED_ANCHOR_CHANGES`.
2. **Pitfall B — Backward Compatibility for Core & Stage 3 Tests:**
   Keep `router-v1`/`v2`/`v3`, `core-m2-v3`, `core_experts()`, `stage3_experts()`, and explicit `{"modality": "..."}` JSON payloads working identically so no existing unit/integration tests break.
3. **Pitfall C — Host CLI Lazy-Import Discipline (`src/hai/cli/main.py`):**
   Keep all `hai.models.*` imports deferred inside command branches so pure-Python CLI commands (`hai data verify`, `hai router build-multimodal-dataset`, `hai --help`) work cleanly on hosts without ROCm `torch`.
4. **Pitfall D — Network-Free, Fresh-Clone Unit Tests:**
   `tests/unit/` and GitHub Actions CI (`ubuntu-latest` with zero ignored `artifacts/` or `data/raw/`) must pass offline using lightweight synthetic fixtures in `tmp_path` and `pytest.importorskip("torch", exc_type=ImportError)` guards around PyTorch tests.
5. **Pitfall E — Checksum & Tree Manifest Discipline (`REPO_TREE.txt` & `SHA256SUMS.txt`):**
   Always regenerate `REPO_TREE.txt` (indented `+ dir` / `- file` format) and `SHA256SUMS.txt` (excluding `{"REPO_TREE.txt", "SHA256SUMS.txt", "requirements.lock.txt", "requirements.in", "pyproject.toml", ".github/dependabot.yml", ".github/workflows/ci.yml"}`) after every file addition/edit, and verify `sha256sum -c SHA256SUMS.txt --quiet` and `python3 scripts/verify-scaffold.py` pass.

---

## 2. Ordered Workstreams (`WS-1` through `WS-6`)

### `WS-1`: Unified `all_experts()` & Untagged Structural Dispatch (`src/hai/experts/protocol.py`, `tests/unit/test_protocol.py`)
- Update `_parse_modality_payload(prompt, expected_modality)` in `src/hai/experts/protocol.py`:
  - If `"modality"` is explicitly set in the parsed JSON dict, enforce exact match as before (`== expected_modality` else `not_applicable`).
  - If `"modality"` is omitted, infer structural compatibility strictly from payload keys:
    - `"graph"`: `"features"` and `"adjacency"` present,
    - `"vision"`: `"image"` present and `"question"` absent,
    - `"visual_qa"`: `"image"` and `"question"` both present,
    - `"audio"` / `"speech_asr"`: `"waveform"` present (and no `"image"` / `"features"`), allowing both audio experts to compete on untagged waveforms cleanly without modality-tag leakage.
- Add `all_experts(train_records=None, root=None, require_real_checkpoints=False)` combining `core_experts(...)` and `stage3_experts(...)` (`11` total specialists: `6` core + `5` Stage 3), keeping lazy `torch` imports so CPU-only tests never fail on import.
- Ensure text/formal core specialists (`symbolic`, `wtable-lm`, `neuro-symbolic`, `transformer-mla`, `mamba2-ssd`, `hybrid-8-1`) return `not_applicable` cleanly on JSON modality payloads (`features`/`adjacency`/`image`/`waveform`).
- Add unit tests in `tests/unit/test_protocol.py` verifying explicit-tag behavior, untagged structural dispatch (`vision` vs `visual_qa` vs `graph` vs `audio`/`speech_asr`), corrupt payload `status="error"`, and `all_experts()` completeness.

### `WS-2`: Split-Isolated `multimodal-routing-v1` Benchmark (`configs/benchmarks/multimodal-routing-v1.yaml`, `src/hai/evaluation/multimodal_benchmark.py`, `tests/unit/test_multimodal_routing.py`)
- Create `configs/benchmarks/multimodal-routing-v1.yaml` defining balanced, strictly split-isolated partitions built deterministically from existing local assets (`TRAIN`, `VALIDATION` -> `validation_cal` / `validation_eval`, frozen `TEST`):
  - `text_core`: sampled strictly from matching `core-objective-v3` splits (preserving `TRAIN`/`VALIDATION`/`TEST` isolation),
  - `graph_relational`: generated from `relational-graphs-v2` matching `TRAIN`/`VALIDATION`/`TEST` seeds (`source_overlap_with_train == False`),
  - `vision_garment`: sampled strictly from matching `fashion-mnist-v1` splits (`28x28` untagged `{"image": ...}`),
  - `visual_reasoning`: generated strictly within matching `fashion-mnist-v1` splits (`56x56` `2x2` untagged `{"image": ..., "question": ...}`),
  - `audio_digit`: sampled strictly from speaker-disjoint `fsdd-v1` splits (untagged `{"waveform": ..., "sample_rate": 8000}`),
  - `speech_asr`: synthesized from same-split `fsdd-v1` clips (`2–5` concatenated digits with `40–120 ms` silence gaps, untagged `{"waveform": ..., "sample_rate": 8000}`),
  - `corrupt_modality` (in `validation_eval` and `test`): deterministic malformed JSON, non-finite arrays, wrong shapes (`32x32` image, mismatched adjacency), empty waveform/question, out-of-range `target_node`, and high-z-score OOD strings/arrays with expected structured failure outcomes (`error` or `abstain`).
- Write split manifests (`data/benchmarks/multimodal-routing-v1/manifest.json` + JSONL splits; keep large generated JSONL data gitignored per `.gitignore`, committing config/code + benchmark provenance hash) and enforce SHA-256 + split-isolation verification (`verify_multimodal_benchmark`).
- Guard heavy waveform/image inline sizes cleanly (deterministic quantized JSON float rounding `round(x, 4)` so benchmark files remain compact and fast to load).

### `WS-3`: Leakage-Free Multimodal Feature Extractor & `router-v4` (`src/hai/routing/router.py`, `configs/routing/router-v4.yaml`)
- Create `configs/routing/router-v4.yaml` (`id: router-v4`, `output_dir: artifacts/routers/router-v4`, `leakage_free: true`, `cost_weight: 0.15`, `confidence_threshold: 0.50`, `ood_z_threshold: 8.0`).
- Extend `_DEFAULT_EXPERT_COSTS` cleanly in `src/hai/routing/router.py` with measured inference cost priors for all `11` specialists (preserving exact existing costs for the `6` core experts).
- Implement `extract_multimodal_features(record_or_prompt)` (strictly never reading `"category"`, `"modality"`, or `"task_family"`):
  - When input is structured JSON without `"question"`, zero non-applicable raw-text syntactic triggers and compute structural/signal features:
    - `is_json_payload`, `has_graph_keys`, `has_image_key`, `has_question_key`, `has_waveform_key`,
    - `graph_node_count_norm`, `image_height_norm`, `image_width_norm`, `question_length_norm`,
    - `waveform_duration_sec`, `waveform_sample_count_norm`, `waveform_rms`, `waveform_zcr`, `waveform_silence_fraction`, `waveform_active_segments_norm` (envelope-based pause/syllable transition counter separating isolated ~0.3–0.6s clips from `2–5` digit utterances ~1.0–2.5s cleanly).
  - When input has `"question"` (VQA) or is plain text (`text_core`), run `extract_features(...)` on the text/question string.
- Support `--mode multimodal` training and evaluation over `TRAIN` only (`train_multimodal_router`), persisting `router.json` + `router.json.sha256` + `metadata.json`.
- Add unit tests in `tests/unit/test_multimodal_routing.py` asserting:
  - Identical feature vectors when `"category"` / `"modality"` metadata labels are mutated (strict zero leakage),
  - Accurate separation of single-digit waveforms vs concatenated multi-digit waveforms without label inspection,
  - Corrupt/OOD high-z-score inputs trigger abstention cleanly.

### `WS-4`: Unified Multimodal Orchestrator, `EVALUATION.md` §1 Fix, & `P25` CLI (`src/hai/evaluation/multimodal_system.py`, `src/hai/cli/main.py`)
- Create `src/hai/evaluation/multimodal_system.py` and `configs/ablation/multimodal-routing-v1.yaml`:
  - Reuse `verify_inference_result`, per-expert held-out calibrators (core `calibrator-v3.json` fitted on `validation_cal` + Stage 3 per-expert calibrators loaded via SHA-256 verification), and `evidence_hierarchy_consensus`.
  - **Implement `EVALUATION.md` §1 fix:** when scoring `exact_formalized` verification outputs, preserve calibrated specialist probability (`apply_calibrator_score`) instead of overriding confidence to `1.0` (retaining `1.0` strictly for `exact_deterministic`).
  - Implement and score all baseline & system variants on the exact same records:
    - `multimodal-router` (`router-v4`),
    - `modality-rule` (hand-coded rule dispatcher calling compatible specialists by raw input keys without learned signal/cost routing),
    - `all-experts` (invokes all `11` specialists per record),
    - `majority` and seeded `random` empirical baselines computed directly on the evaluated split.
  - Record multi-seed bootstrap 95% CIs (`seeds=[1337, 2027, 31415]`), `task_accuracy`, `selective_accuracy`, `coverage`, cost-adjusted utility (`task_accuracy - cost_weight * mean_cost`), `calls_per_request`, `mean_active_parameters`, `irrelevant_expensive_call_rate` (fraction of requests invoking high-cost `>= 0.25` experts outside the relevant expert set for valid inputs), `corrupt_fault_isolation_rate`, held-out `ECE` / `Brier`, median/p95 latency, and peak ROCm memory.
- Add `P25` CLI subcommands to `src/hai/cli/main.py` (with lazy `torch` imports + `log_cli_run` MLflow logging):
  - `hai router build-multimodal-dataset`
  - `hai router train --mode multimodal` (preserving existing `hai router train` single-mode path unchanged)
  - `hai system evaluate --suite multimodal-routing-validation` (and `--suite multimodal-routing-test`).

### `WS-5`: ROCm Container Execution, Registry/Cards/Reports, & `P26` Unlock
- Inside `docker compose run --rm hai`, execute cleanly:
  1. `hai router build-multimodal-dataset`
  2. `hai router train --mode multimodal`
  3. `hai system evaluate --suite multimodal-routing-validation`
  4. Single frozen `TEST` evaluation: `hai system evaluate --suite multimodal-routing-test` (`require_real_checkpoints=True`).
- Apply `AGENTS.md` gate honesty:
  - Author `docs/model-cards/router-v4.md` and `docs/experiment-reports/P25-multimodal-routing-YYYY-MM-DD.md`.
  - Add `P25-MULTIMODAL-ROUTER-V4` entry in `experiments/registry.yaml`.
  - If all `ADR-0008` acceptance criteria pass, transition `P25` -> `passed` and `P26` (`World model`) -> `ready` in `docs/status/phase-state.yaml`, and update `ADR-0008`, `README.md`, `START_HERE.md`, `ARCHITECTURE.md`, `EVALUATION.md`, and `RESEARCH_PLAN.md`. (If any baseline ties or beats `router-v4`, record `passed-negative-result` honestly and remediate before advancing.)

### `WS-6`: Offline Verification, Post-Edit `audit`, Two-Commit Provenance, & CI Pass
1. Run `make check`, `python3 scripts/verify-scaffold.py`, `python3 scripts/check-phase.py`, `sha256sum -c SHA256SUMS.txt --quiet`, `git diff --check`, and `docker compose run --rm hai pytest -m 'not slow' -q`.
2. Verify offline fresh-clone CI in `/tmp/` with zero ignored artifacts present.
3. Run post-edit `audit` subagent with exact `EXPECTED_FILES`.
4. Commit with two-commit provenance binding (`Commit 1`: code/configs/docs/tests; `Commit 2`: `git_commit` + `main_commit` binding in `experiments/registry.yaml` + refreshed `REPO_TREE.txt` & `SHA256SUMS.txt`), pass GitHub Actions `CI` + `CodeQL` on a temporary `ci/p25` branch, fast-forward `origin/main`, and delete the temporary branch.

---

## 3. Acceptance Gate Checklist (`ADR-0008` + `P25` Plan)

- [ ] `multimodal-routing-v1` constructed cleanly from matching `TRAIN` / `validation_cal` / `validation_eval` / frozen `TEST` splits with zero modality/category leakage and `source_overlap_with_train == False` on all FSDD-derived audio/ASR items.
- [ ] `router-v4` beats `modality-rule` on frozen `TEST` `task_accuracy` (non-overlapping 95% bootstrap CIs) and cost-adjusted utility (`task_accuracy - cost_weight * mean_cost`).
- [ ] `router-v4` achieves within `<= 2.0 pp` of `all-experts` accuracy with `>= 5x` fewer calls/request, `>= 4x` fewer active parameters/request, and `< 5%` irrelevant expensive expert invocation rate.
- [ ] `100%` of `corrupt_modality` probes return structured `"error"` / `"abstain"` responses without crashing.
- [ ] Held-out calibration (`ECE` / `Brier`, with `EVALUATION.md` §1 `exact_formalized` fix), latency (`median` / `p95`), and peak ROCm VRAM recorded across `core_experts` + `stage3_experts` (`require_real_checkpoints=True`).
- [ ] Host `make check`, ROCm container `pytest -m 'not slow'`, fresh-clone offline CI, `SHA256SUMS.txt`, post-edit `audit`, and GitHub Actions `CI` + `CodeQL` all pass cleanly.

---

## 4. Ready-to-Paste Kickoff Prompt for Fresh `/plan` Session

```text
Follow AGENTS.md, docs/decisions/ADR-0008-unified-multimodal-routing-and-orchestration.md, and docs/phase-plans/P25-IMPLEMENTATION-PLAN.md strictly to implement and validate P25 (Unified multimodal router and expert orchestration) and unlock P26.

1. Read the mandatory AGENTS.md authority files plus ADR-0008, P25-unified-multimodal-router-and-expert-orchestration.md, and P25-IMPLEMENTATION-PLAN.md first.
2. Preserve all frozen Stage 1–3 assets listed in P25-IMPLEMENTATION-PLAN.md §0, preserve all v1–v3 configs/tests and explicit Stage 3 "modality" JSON adapter behavior intact, keep hai.models.* lazy-imported in src/hai/cli/main.py, and do NOT modify protected verification anchor files (`Makefile`, `pyproject.toml`, `.github/workflows/ci.yml`, `scripts/verify-scaffold.py`, `scripts/check-phase.py`, `.agents/*`).
3. Spawn `audit` in `MODE: BASELINE`, then implement WS-1 through WS-4 with network-free unit tests in `tests/unit/` (synthetic in-memory/tmp_path fixtures, guarding torch tests with `pytest.importorskip("torch", exc_type=ImportError)`).
4. Once `make check` and offline unit tests pass, execute WS-5 inside `docker compose run --rm hai` (zero external downloads needed; all datasets are already local):
   - `hai router build-multimodal-dataset`
   - `hai router train --mode multimodal`
   - `hai system evaluate --suite multimodal-routing-validation`
   - `hai system evaluate --suite multimodal-routing-test` (single frozen TEST pass with `require_real_checkpoints=True`)
5. Complete WS-6: author `docs/model-cards/router-v4.md` and `docs/experiment-reports/P25-multimodal-routing-*.md`, update `experiments/registry.yaml` and `docs/status/phase-state.yaml` honestly (`P25 -> passed`, `P26 -> ready` only if every ADR-0008 gate passes; otherwise `passed-negative-result` and remediate), update README/START_HERE/ARCHITECTURE/EVALUATION/RESEARCH_PLAN/ADR-0008, regenerate `REPO_TREE.txt` & `SHA256SUMS.txt`, pass host + ROCm container + fresh-clone offline tests + post-edit `audit`, bind two-commit git provenance + pass GitHub Actions CI/CodeQL via a temporary `ci/...` branch before fast-forwarding `origin/main`, and clean up the temporary branch.
```
