# ADR-0006: Stage 2B Remediation — Genuine Neural SFT Formalization, Live BPE PDA Decoding, Per-Specialist Calibration, and Clean Git Provenance

## Status

Accepted — Supplement to `ADR-0005` (2026-12-04). Holds `P14` (`Core heterogeneous ablation study and M2 freeze`) in `remediating` until Stage 2B acceptance criteria pass.

## Context

A forensic audit on 2026-12-04 verified that **Stage 1** and **Stage 2A** under [ADR-0005](ADR-0005-core-remediation-and-hybrid-architecture.md) and [STAGE-1-2-REMEDIATION-PLAN.md](../phase-plans/STAGE-1-2-REMEDIATION-PLAN.md) succeeded cleanly on the foundational hygiene, security, sequence modeling, and ROCm pretraining fronts:

- **Stage 1 Passed:** `scripts/verify-scaffold.py` validates phase-graph integrity (`--fresh` preserved); duplicate empty `src/hai/graphs/` was removed; `REPO_TREE.txt` and `SHA256SUMS.txt` pass `100%`; `src/hai/common/checkpoints.py` enforces pre-load SHA-256 verification + `weights_only=True`/`safetensors` with zero `weights_only=False` calls left in `src/`; host Z3 vs `exact_rational` separation works cleanly; `main_commit` links all `27/27` `experiments/registry.yaml` entries to `main`; and toy/smoke phases (`P18`, `P20`–`P24`) were honestly demoted to `passed-smoke-only` (`P25` re-blocked).
- **Stage 2A Passed (Scratch Core Architectures & ROCm Pretraining):** Pure-PyTorch/ROCm implementations in `src/hai/models/mla.py`, `src/hai/models/mamba2_ssd.py`, `src/hai/models/factor_engram.py`, `src/hai/memory/wtable.py`, `src/hai/models/hybrid_core.py`, and `src/hai/decoding/pda.py` faithfully match [docs/research/heterogeneous-edge-intelligence-v2.md](../research/heterogeneous-edge-intelligence-v2.md). Across the **full** `2,173,440`-token (`4,245` blocks) TinyStories validation split at matched `4.92M` `TRAIN` tokens on AMD RX 7900 GRE (`bf16`):
  - Legacy `TFRM-0001`: `ppl = 1243.84`
  - Legacy `GRU-0001`: `ppl = 412.45`
  - Scratch `TMLA-0001` (`28.45M` params): `ppl = 33.26`
  - Scratch `MSSD-0001` (`33.66M` params): `ppl = 21.04` (`36.85%` token-error complementarity vs `GRU-0001`)
  - Scratch `HYBR-0001` (`34.37M` params, 8:1 Mamba-2 SSD + Decoupled-RoPE MLA + FactorEngram + `TRAIN`-compiled `1.32 MB` `wtable-lm`): **`ppl = 19.60`**

However, forensic inspection of the **Stage 2B (`P14-CORE-M2-V2`) benchmark and M2 orchestration layer** uncovered **6 scientific, architectural, and provenance defects** that prevent declaring `P14` fully `passed` under `AGENTS.md` (*Gate-honesty rule*):

1. **D1 — Regex Word-Problem Slot-Filling Instead of Genuine Neural SFT Formalization (`src/hai/experts/protocol.py:780-851`, `src/hai/models/hybrid_core.py:801-810`, `configs/benchmarks/core-v2.yaml`):**
   - `NeuroSymbolicFormalizerExpert.fit_on_train_records` trains a Naive-Bayes classifier for `op`, while `_formalize_prompt` constructs `formal_expr` using hardcoded English keyword/regex templates (`"packs"`, `"boxes"`, `"gave"`, `"minus"`, unit lookup dicts) matched directly to `_make_record_v2` in `src/hai/evaluation/benchmark.py:285-363`.
   - Meanwhile, `sft_adapt_hybrid_model` only fine-tunes neural checkpoints on `{"answer": ...}`—never on `{"op": ..., "formal_expr": ...}`—and `core-v2.yaml` provides only `samples_per_category: 16` (`4` word problems per operation in `TRAIN`), causing all 3 scratch neural adapters to score `0.0000` on `word_problems` while the regex-assisted `neuro-symbolic` adapter scores `1.0000`.
2. **D2 — Synthetic Post-Hoc Character-Vocab PDA Playback (`src/hai/experts/protocol.py:289-313, 612-651`):**
   - Whenever `_candidate_pool(prompt)` is non-empty (`story_comprehension`, `language_classification`), `PDANeuralSequenceExpert`, `WTableLanguageExpert`, and `NeuroSymbolicFormalizerExpert` select the answer first and pass the already-chosen JSON string into `_pda_decode_chosen_answer`, which builds a throwaway single-string character vocabulary rather than decoding token-by-token through `PDAConstrainedDecoder` over `bpe-8192-v1`. Furthermore, live BPE `decode_from_score_fn` (`protocol.py:680`) caps `max_tokens=24`, whereas serialized `formalizer` payloads require ~`31–38` BPE tokens.
3. **D3 — Pooled Global Isotonic Calibration Crushes Valid Confidence & Split-Disjoint Sentiment Adjectives (`src/hai/calibration/engine.py:165-177`, `artifacts/calibration/calibrator-v2.json:24-28`, `src/hai/evaluation/benchmark.py:239-241`):**
   - `_collect_expert_samples` pools raw confidence scores from all 6 heterogeneous specialists into one shared 1D isotonic calibrator. Uncalibrated neural scores (`0.50–0.96`) on zero-accuracy symbolic math/graph tasks collapse the entire `[0.3726, 0.9586]` interval (`171` samples, `42` correct) to a flat **`0.2456`** (`< 0.55` threshold), forcing valid neural and `wtable-lm` `language_classification` predictions to abstain (`0.0000` across `all-experts` and all neural variants; `0.1250` on `heterogeneous-core`).
   - Additionally, `benchmark.py:239-241` partitions `_POS_ADJS` / `_NEG_ADJS` modulo-3 across `train`/`validation`/`test`, leaving zero `TRAIN` adjective overlap on `TEST` for table/n-gram models.
4. **D4 — Consensus Confidence-Averaging Penalizes Specialist Agreement (`src/hai/verification/layer.py:339-356`):**
   - `evidence_hierarchy_consensus` scores agreeing unverified answers by `sum(conf) / len(best_members)`. When a well-calibrated specialist (`0.73` confidence) agrees with a lower-confidence specialist (`0.2456`), their average drops to `0.488 < 0.55`, causing `all-experts` to abstain precisely because a second model agreed.
5. **D5 — Ad-Hoc Story Heuristic in `WTableLanguageExpert` & `hybrid-8-1-wtable` Slice Bug (`src/hai/experts/protocol.py:403-432`, `src/hai/evaluation/ablation.py:171-174`):**
   - `WTableLanguageExpert._score_story_in_context` uses a handwritten sentence word-overlap formula (`2.0 * overlap + 0.05 * idx`) rather than querying `WTableBank`'s in-context/compiled channels.
   - `ablation.py:171-174` slices `[:1]` over `("hybrid-8-1", "wtable-lm")`, silently testing `"hybrid-8-1"` on GPU runs and `"wtable-lm"` on CPU fixtures.
6. **D6 — Uncommitted Working Tree & Pre-Commit Registry Placeholders (`experiments/registry.yaml:522-722`, `docs/status/phase-state.yaml`):**
   - Stage 1 and Stage 2 changes remain uncommitted on top of `0bf8b01`, so the 7 new `experiments/registry.yaml` entries carry `git_commit: '0bf8b01'`, and `P09`–`P13` notes in `phase-state.yaml` remain stale v1 descriptions.

## Decision

Execute **Stage 2B** remediation while freezing and reusing the validated **Stage 2A** base LM checkpoints (`TMLA-0001`, `MSSD-0001`, `HYBR-0001`, and `artifacts/wtable/tinystories-v2/tables.npz`):

1. Introduce immutable **`core-objective-v3`** (`configs/benchmarks/core-v3.yaml`, preserving `core-objective-v2` intact) with `256` `TRAIN` / `64` `VALIDATION` / `64` `TEST` records per category, varied natural-language word-problem phrasings, and shared sentiment vocabulary across prompt-disjoint splits.
2. Fit **per-specialist held-out calibrators** (`calibrators_by_expert`) on `validation_cal` with backward-compatible global fallback on tiny fixtures (`artifacts/calibration/calibrator-v3.json`).
3. Make unverified consensus confidence **monotonic under agreement** (`max_conf` ranking/thresholding rather than mean confidence dilution).
4. Train a genuine scratch SFT formalizer **`HYBR-0001-FORMAL-SFT`** (initialized from `HYBR-0001`, plus `-SFT-V3` direct-answer adaptations on `core-objective-v3` `TRAIN`) that emits `{"op": ..., "formal_expr": ...}` using **live BPE `PDAConstrainedDecoder`** (`max_tokens=64`) over `bpe-8192-v1`, retiring `_pda_decode_chosen_answer` character playback and explicitly relegating regex formalization solely to labeled CPU unit-test fixtures (`heuristic-formalizer-cpu-fixture`).
5. Route `WTableLanguageExpert` story scoring through real `WTableBank` in-context channels and cleanly separate `hybrid-8-1` vs `wtable-lm` in `configs/ablation/core-m2-v3.yaml`.
6. Execute a clean **two-commit git provenance sequence** so every file, checksum (`SHA256SUMS.txt`), `REPO_TREE.txt`, and `experiments/registry.yaml` `git_commit` / `main_commit` resolves cleanly with `git status` empty.

## Alternatives Considered

1. **Accept `P14` as `passed` on `core-m2-v2` as-is:** Rejected; violates `AGENTS.md` (*Gate-honesty rule*) because `word_problems` relied on regex slot extraction and pooled calibration/consensus distorted `language_classification`.
2. **Retrain base LMs (`TMLA-0001`, `MSSD-0001`, `HYBR-0001`) from scratch again:** Unnecessary and wasteful; all three base pretraining checkpoints passed full-split validation (`ppl = 33.26`, `21.04`, `19.60`) and SHA-256 verification.

## Consequences

- **Positive:** Resolves all 6 Stage 2B integration and provenance issues cleanly with only short (`~1–3` minute) SFT adaptation and M2 evaluation runs in ROCm, yielding an uncompromised end-to-end heterogeneous baseline prior to remediating `P18` / `P20`–`P24` and unlocking `P25`.
- **Negative / Cost:** Requires generating `core-objective-v3`, running brief ROCm SFT + `core-m2-v3` evaluation, and executing a two-step commit sequence for exact registry commit hashes.

## Evidence

- [docs/decisions/ADR-0005-core-remediation-and-hybrid-architecture.md](ADR-0005-core-remediation-and-hybrid-architecture.md)
- [docs/phase-plans/STAGE-2B-REMEDIATION-PLAN.md](../phase-plans/STAGE-2B-REMEDIATION-PLAN.md)
- [docs/experiment-reports/P14-v2-core-heterogeneous-ablation-m2-2026-12-04.md](../experiment-reports/P14-v2-core-heterogeneous-ablation-m2-2026-12-04.md)
- [docs/research/heterogeneous-edge-intelligence-v2.md](../research/heterogeneous-edge-intelligence-v2.md)
