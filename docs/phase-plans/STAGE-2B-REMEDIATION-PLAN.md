# Stage 2B Remediation Plan (`ADR-0006`)

**Authority:** `docs/decisions/ADR-0006-stage-2b-neuro-symbolic-and-calibration-remediation.md` (supplement to `ADR-0005`)  
**Reference Architecture:** `docs/research/heterogeneous-edge-intelligence-v2.md`  
**Verification Policy:** `.agents/rules/verification.md` (run `audit` in `MODE: BASELINE` first; after edits run `audit` with `EXPECTED_FILES` and the Stage 1 `APPROVED_ANCHOR_CHANGES` list below until Commit 1 lands).

---

## 0. Frozen Validated Assets (DO NOT Retrain Base LMs)

Stage 1 and Stage 2A passed full forensic verification on 2026-12-04 (`make check`: `44 passed, 12 skipped`; ROCm container `pytest -m 'not slow' -q`: `69 passed in 37.43s`; full-split `2,173,440`-token TinyStories validation perplexity dropped from `1243.84` → `33.26` → `21.04` → **`19.60`**). **Reuse these frozen SHA-256-verified artifacts without retraining the base sequence models:**

| Artifact | Purpose / Metric | Exact SHA-256 |
| :--- | :--- | :--- |
| `artifacts/wtable/tinystories-v2/tables.npz` | `WTBL-0001` (`1,323,262` B, `18` ch, `80,000` `TRAIN` stories) | `67305db570b1f947ef5ca7550a7247deb62ec245d72c4fba983c6ce127af6600` |
| `artifacts/checkpoints/TMLA-0001/checkpoint.pt` | `TMLA-0001` (`28.45M` Transformer-MLA, full-val `ppl = 33.26`) | `2ed2e69f8c5e210c33feeecdd5527ebc5055b909446844aca4824c76be84bcfa` |
| `artifacts/checkpoints/MSSD-0001/checkpoint.pt` | `MSSD-0001` (`33.66M` Mamba-2 SSD, full-val `ppl = 21.04`) | `eaab17617e3181eee14701d87e197f6f3cb3056aabb1931c7415e0e78ec7729a` |
| `artifacts/checkpoints/HYBR-0001/checkpoint.pt` | `HYBR-0001` (`34.37M` 8:1 + FactorEngram + `wtable`, `ppl = 19.60`) | `48df15140b4e411ee7bad8cbf606ed33f13ebd8f457b1d18a42e1b5717777f5d` |
| `data/manifests/core-objective-v2.yaml` | Historical M2-v2 manifest (`preserve intact`) | `b76c723938017022c4961135e88c073ffa62861c5c1ff772970ba26628faf797` |
| `artifacts/ablations/core-m2-v2.json` | Historical M2-v2 ablation record (`preserve intact`) | `27824ef90082df10e66a5e19c59e5b20100e7af2bd005850cc7b1bcff6414228` |

---

## 1. Critical Pre-Flight Pitfalls & Guardrails

1. **Pitfall A — Uncommitted Stage 1 Protected Anchor Edits (`audit` Subagent):**
   Until **Commit 1** lands, `git status --porcelain` contains previously approved Stage 1 edits to protected anchor paths. When invoking `audit` **before Commit 1**, pass:
   ```text
   APPROVED_ANCHOR_CHANGES: ["Makefile", "pyproject.toml", "scripts/verify-scaffold.py", ".agents/hooks.json", ".agents/hooks/guard_anchors.py", ".agents/rules/verification.md", ".agents/agents/audit/agent.md"]
   ```
   Do **NOT** make further edits to those anchor files during Stage 2B.
2. **Pitfall B — Immutable Benchmarks (`src/hai/evaluation/benchmark.py:378`):**
   `generate_benchmark` refuses to overwrite existing benchmark directories or manifests. Never delete or overwrite `core-objective-v2`; create **`configs/benchmarks/core-v3.yaml`** (`id: core-objective-v3`, `version: 3`) instead.
3. **Pitfall C — BPE Token Budget in `PDAConstrainedDecoder` (`src/hai/experts/protocol.py:680`):**
   Verified against `artifacts/tokenizers/bpe-8192-v1/tokenizer.json`: `TokenPrefixMap.from_tokenizer_file` and `PDAConstrainedDecoder.allowed_token_mask` accept all 4 `formalizer` schemas and `direct_answer` token-by-token (`DONE`, `eos_valid=True`), **but** `{"op": "linear_equations", "formal_expr": "4*x +7 = 23"}` spans `35` BPE tokens whereas `protocol.py:680` currently hardcodes `max_tokens=24`. Raise this to **`max_tokens=64`** for `schema="formalizer"` and **`max_tokens=36`** for `schema="direct_answer"`.
4. **Pitfall D — Keeping `REPO_TREE.txt` & `SHA256SUMS.txt` Synchronized:**
   Regenerate both manifests from `git ls-files -c -o --exclude-standard` (excluding `REPO_TREE.txt` and `SHA256SUMS.txt` themselves) right before running `sha256sum -c SHA256SUMS.txt` and before each commit.
5. **Pitfall E — Respect Host vs Container Roles:**
   Run fast CPU verification (`make check`, `python3 scripts/verify-scaffold.py`, `sha256sum -c SHA256SUMS.txt`, and `audit`) on host, and run PyTorch/ROCm SFT adaptation + ablation evaluation (`docker compose run --rm hai ...`) inside the pinned ROCm container only after CPU unit tests pass.

---

## 2. Ordered Workstreams (`WS-1` through `WS-6`)

### `WS-1`: `core-objective-v3` Governed Benchmark (`src/hai/evaluation/benchmark.py`, `configs/benchmarks/core-v3.yaml`, `tests/unit/test_core_v2_pipeline.py`)

- Update `generate_benchmark` in `src/hai/evaluation/benchmark.py` to support optional per-split sample counts (`train_samples_per_category`, `validation_samples_per_category`, `test_samples_per_category`, falling back to `samples_per_category` for v1/v2 backward compatibility).
- Add `_make_record_v3` (or `version >= 3` branch) with two key scientific fixes over v2:
  1. **`language_classification`:** Expand shared sentiment lexicons (16+ positive adjectives, 16+ negative adjectives, 12+ positive actions, 12+ negative actions, plus varied sentence templates and neutral scene clauses) across all 3 splits, removing v2's `i % 3 == split_offset` partition (`benchmark.py:239-241`) that forced zero `TRAIN` adjective overlap on `TEST` while still enforcing strict prompt uniqueness via `seen_prompts` across all splits.
  2. **`word_problems`:** Add >= 4 varied natural-language phrasings per operation (`arithmetic`, `linear_equations`, `unit_conversion`, `date_arithmetic`) so `256` `TRAIN` problems teach the scratch neural formalizer genuine prompt-to-JSON mapping across surface forms (`formal_target` attached **only** when `split == "train"`, never on `validation` or `test`).
- Create `configs/benchmarks/core-v3.yaml` (`id: core-objective-v3`, `version: 3`, `split_seed: 2027`, `train_samples_per_category: 256`, `validation_samples_per_category: 64`, `test_samples_per_category: 64`) and generate `data/benchmarks/core-objective-v3/` + `data/manifests/core-objective-v3.yaml` (`2,304` `TRAIN`, `576` `VALIDATION`, `576` `TEST`).
- Add unit tests verifying split disjointness, zero `formal_target` leakage into `validation`/`test`, and shared-lexicon sentiment separability without hardcoded v1 strings.

### `WS-2`: Per-Specialist Held-Out Calibration (`src/hai/calibration/engine.py`, `src/hai/evaluation/ablation.py`, `tests/unit/test_calibration.py`)

- Refactor `calibrate()` in `src/hai/calibration/engine.py` so `validation_cal` fits **per-specialist** isotonic calibrators (`calibrators_by_expert[expert_id]`) alongside a fallback global `calibrator` curve for unseen specialists or miniature fixtures (`< 8` answered samples for an expert):
  - Store `calibrators_by_expert` inside the persisted JSON artifact (`artifacts/calibration/calibrator-v3.json` + `.sha256` sidecar), preserving backward compatibility with legacy global-only artifacts.
  - Record per-expert `calibration_ece`, `calibration_brier`, and `validation_eval` sample counts.
- Update `apply_calibrator_score(artifact, raw_score, expert_id: str | None = None)` to consult `calibrators_by_expert[expert_id]` when available, falling back to `artifact["blocks"]` cleanly when `expert_id is None` or absent.
- Pass `expert_id=eid` at `src/hai/evaluation/ablation.py:196`.
- Add unit tests in `tests/unit/test_calibration.py` proving a zero-accuracy specialist on math does not collapse calibrated confidence of an accurate language specialist to `0.25`.

### `WS-3`: Monotonic Consensus Under Specialist Agreement (`src/hai/verification/layer.py`, `tests/unit/test_verification.py`)

- Update `evidence_hierarchy_consensus` (`src/hai/verification/layer.py:339-356`):
  - Group non-rejected, unverified candidates by `str(res.answer)`.
  - Compute `max_conf = max(conf for _, conf in members)` and `mean_conf = sum(conf for _, conf in members) / len(members)`.
  - Select `best_key, best_members = max(grouped.items(), key=lambda item: (max(c for _, c in item[1]), len(item[1]), sum(c for _, c in item[1]) / len(item[1])))`.
  - Compare `group_conf = max(conf for _, conf in best_members)` against `confidence_threshold` and return `confidence=group_conf`.
  - Add unit tests in `tests/unit/test_verification.py` asserting: (a) `[("library", 0.73), ("library", 0.24)]` accepts `"library"` with `0.73 >= 0.55` rather than diluting to `0.485` and abstaining; (b) `[("x", 0.25), ("x", 0.25), ("x", 0.25)]` still abstains below `0.55`.

### `WS-4`: Genuine Scratch Neural SFT Formalizer & Live BPE PDA Decoding (`src/hai/models/hybrid_core.py`, `src/hai/experts/protocol.py`, `tests/unit/test_core_v2_pipeline.py`)

- Generalize `sft_adapt_hybrid_model` in `src/hai/models/hybrid_core.py` (or add `sft_adapt_formalizer_model`) with `target_schema: str = "direct_answer"`:
  - When `target_schema == "formalizer"`: train strictly on `TRAIN` records containing `formal_target` using target `json.dumps({"op": target["op"], "formal_expr": target["formal_expr"]}, ensure_ascii=False)` + `<eos>`, loss-masked to the JSON target tokens.
  - When `target_schema == "direct_answer"`: train on `{"answer": rec["answer"]}` + `<eos>` on `core-objective-v3` `TRAIN` (producing `TMLA-0001-SFT-V3`, `MSSD-0001-SFT-V3`, `HYBR-0001-SFT-V3`, and `HYBR-0001-FORMAL-SFT` initialized from frozen base checkpoints via `verify_and_load_checkpoint`).
- Refactor `NeuroSymbolicFormalizerExpert` in `src/hai/experts/protocol.py`:
  - **Primary Mode (`neuro-symbolic-v3`):** Accepts a loaded `HybridSequenceModel` checkpoint (`HYBR-0001-FORMAL-SFT`) + `tokenizer` + `TokenPrefixMap` (`bpe-8192-v1`), generates JSON **token-by-token via `PDAConstrainedDecoder(..., schema="formalizer")` (`max_tokens=64`)**, parses `{"op": ..., "formal_expr": ...}`, runs `SymbolicExpert` exact evaluation, verifies via `verify_inference_result`, and returns exact verified provenance (zero regex number/unit slot extraction!).
  - **CPU Unit-Test Fallback Only:** Rename the old heuristic path cleanly as an explicit fallback used **only** when `model is None` (CPU fixtures without checkpoints), labeled `model_version="heuristic-formalizer-cpu-fixture"`, and reject it whenever `require_real_checkpoints=True` in governed ablations.
- Eliminate synthetic character-vocab playback `_pda_decode_chosen_answer` (`protocol.py:289-313, 612-651`):
  - Run live token-by-token BPE `PDAConstrainedDecoder` (`schema="direct_answer"`, `max_tokens=36`) on `bpe-8192-v1` inside `PDANeuralSequenceExpert.answer()`.
  - When a prompt explicitly lists closed multiple-choice `Options:` or sentiment classes, apply BPE prefix filtering over the allowed candidate JSON strings **inside** the live BPE step loop rather than choosing first and replaying characters through a toy vocab.

### `WS-5`: Real `WTableBank` In-Context Story Scoring & Clean Ablation Variants (`src/hai/experts/protocol.py`, `src/hai/evaluation/ablation.py`, `configs/ablation/core-m2-v3.yaml`)

- Refactor `WTableLanguageExpert._score_story_in_context` (`src/hai/experts/protocol.py:403-432`) so it encodes story + question tokens into word IDs and scores each option using **actual `WTableBank` in-context transition & recency lookup** (`compile_wtable_from_token_sequences` on the story context window + `query_top_k_batch` over context/TRAIN tables) combined via PDA over the option pool, replacing the handwritten `2.0 * overlap + 0.05 * idx` string heuristic.
- Fix `src/hai/evaluation/ablation.py:171-174` (remove `[:1]` slicing ambiguity): map explicit variant names cleanly (`transformer-mla`, `mamba2-ssd`, `hybrid-8-1`, `wtable-lm`, `neuro-symbolic`, `symbolic-only`, `heterogeneous-core`, `all-experts`). Preserve legacy alias handling only if old config names appear.
- Create `configs/ablation/core-m2-v3.yaml` and verify `router-v3` trains strictly on `core-objective-v3` `TRAIN` empirical specialist utility with zero `record["category"]` leakage.

### `WS-6`: ROCm Execution, Gate Evaluation, Documentation, & Two-Commit Git Provenance

1. **CPU Pre-Flight:** Run `make check`, `python3 scripts/verify-scaffold.py`, and `audit` (remembering `APPROVED_ANCHOR_CHANGES` from §1 Pitfall A).
2. **ROCm Container Verification & Short Runs:**
   - Run `docker compose run --rm hai pytest -m 'not slow' -q`.
   - Run SFT adaptations from frozen SHA-256-verified base checkpoints:
     - `TMLA-0001-SFT-V3` (`from TMLA-0001`),
     - `MSSD-0001-SFT-V3` (`from MSSD-0001`),
     - `HYBR-0001-SFT-V3` (`from HYBR-0001`),
     - `HYBR-0001-FORMAL-SFT` (`from HYBR-0001` on `formal_target`).
   - Fit `router-v3` on `core-objective-v3` `TRAIN`, fit `calibrator-v3` on `validation_cal`, verify ECE/Brier/selective accuracy on `validation_eval`, and run frozen `TEST` **once** for `core-m2-v3` -> `artifacts/ablations/core-m2-v3.json`.
3. **Honest Documentation Updates:**
   - Author `docs/experiment-reports/P14-v3-core-heterogeneous-ablation-m2-2026-12-04.md` and `docs/model-cards/hybrid-formalizer-v3.md`.
   - Update `docs/status/phase-state.yaml`: mark `P14` `passed` (setting `current_phase: P18`, `status: remediating`, clearing Stage 2B blocker) **only** if all criteria pass empirically (`word_problems` solved by genuine neural SFT + BPE PDA + SymPy/Z3, `language_classification` recovered cleanly, `heterogeneous-core` beats every unimodal baseline on accuracy and `all-experts` on cost); otherwise update `P14` honestly (`passed-negative-result` or `remediating`).
4. **Two-Commit Provenance Closeout:**
   - Regenerate `REPO_TREE.txt` and `SHA256SUMS.txt` using:
     ```bash
     python3 - <<'EOF'
     import hashlib, subprocess
     from pathlib import Path
     files = sorted(
         f for f in subprocess.check_output(
             ["git", "ls-files", "-c", "-o", "--exclude-standard"], text=True
         ).splitlines()
         if f not in {"REPO_TREE.txt", "SHA256SUMS.txt"} and Path(f).is_file()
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
             lines.append(f"{'  '*depth}{'-' if val is None else '+'} {name}")
             if val is not None:
                 emit(val, depth + 1)
     emit(tree)
     Path("REPO_TREE.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
     Path("SHA256SUMS.txt").write_text(
         "\n".join(f"{hashlib.sha256(Path(f).read_bytes()).hexdigest()}  {f}" for f in files) + "\n",
         encoding="utf-8",
     )
     EOF
     ```
   - **Commit 1:** Verify `make check`, `scripts/verify-scaffold.py`, `sha256sum -c SHA256SUMS.txt`, and `audit` -> `git add` all Stage 1 + 2A + 2B deliverables and commit (`feat(core): complete Stage 1-2B hybrid M2 remediation (ADR-0005, ADR-0006)`).
   - **Commit 2:** Record Commit 1's short hash (`git rev-parse --short HEAD`) into `git_commit` and `main_commit` on all Stage 2 / Stage 2B entries in `experiments/registry.yaml`, regenerate `SHA256SUMS.txt`, re-verify `make check`, `sha256sum -c SHA256SUMS.txt`, and `audit` (now needing **no** `APPROVED_ANCHOR_CHANGES`), and commit (`docs(provenance): bind Stage 2 and Stage 2B registry entries to commit hash`).

---

## 3. Ready-to-Paste Kickoff Prompt for Fresh Session

```text
Follow AGENTS.md, docs/decisions/ADR-0006-stage-2b-neuro-symbolic-and-calibration-remediation.md, and docs/phase-plans/STAGE-2B-REMEDIATION-PLAN.md strictly to execute Stage 2B and close out git provenance.

1. Read the mandatory AGENTS.md authority files plus ADR-0006 and STAGE-2B-REMEDIATION-PLAN.md first.
2. Do NOT retrain the already-validated base checkpoints (TMLA-0001, MSSD-0001, HYBR-0001) or wtable tinystories-v2, and do NOT alter the Stage 1 protected anchor files; verify their SHA-256 hashes and load them via src/hai/common/checkpoints.py. Note that until Commit 1 lands, `audit` needs the Stage 1 APPROVED_ANCHOR_CHANGES list documented in STAGE-2B-REMEDIATION-PLAN.md §1 Pitfall A.
3. Run `audit` in MODE: BASELINE on host, then execute WS-1 through WS-5 cleanly with unit tests covering per-specialist calibration, monotonic agreement consensus, live BPE PDA decoding (`max_tokens=64` for formalizer / `36` for direct_answer), SFT formalization (`HYBR-0001-FORMAL-SFT`), and real WTableBank in-context story scoring.
4. Once `make check` and `audit` pass on host, you are explicitly pre-authorized to run the short ROCm container pytest suite (`docker compose run --rm hai pytest -m 'not slow' -q`), the SFT adaptations from frozen Stage 2A base checkpoints, `router-v3`/`calibrator-v3` fitting, and the single frozen `core-m2-v3` TEST ablation.
5. Finish WS-6 by regenerating REPO_TREE.txt and SHA256SUMS.txt, updating docs/status/phase-state.yaml honestly based on measured gate results, and executing the two-commit git provenance sequence so `experiments/registry.yaml` binds every Stage 2/2B entry to a real commit hash, `git status` is clean, and all CPU + ROCm + checksum checks pass.
```
