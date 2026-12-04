# ADR-0005: Remediate M2 Core Defects and Adopt Hybrid Mamba-2 SSD + MLA + Compiled-Table Architecture

## Status

Accepted — Explicitly authorized by the project maintainer on 2026-12-03. Supersedes the broken M2 (`P14`) freeze status and amends `ADR-0002` and `ADR-0003` with a formal remediation scope prior to resuming `P25`+.

## Context

A forensic audit of `heterogeneous-ai` through commit `0bf8b01` (`P00`–`P24`) uncovered structural scientific, implementation, and provenance defects that prevent the system from functioning as a genuine heterogeneous model:

1. **Broken M2 Gate (`P14`) & Violation of `ADR-0003`:** In `src/hai/experts/protocol.py`, both learned specialists (`transformer-baseline` and `gru-sequence`) are stubbed out as `NotApplicableExpert`. `P14` reported `heterogeneous-core == symbolic-only` (`28.57%` accuracy) and yet agents proceeded through `P15`–`P24`.
2. **Self-Sabotaged `SymbolicExpert` & Toy Language Task:** `SymbolicExpert.answer()` only dispatches 2 of 7 implemented symbolic categories, dropping coverage from `100%` (`P09`) to `28.57%` (`P10`–`P14`), while `language_classification` in `benchmark.py` checks only `"bright kind helpful"` vs `"dark harsh harmful"`.
3. **Degenerate Routing, Bypassed Ablation, & In-Sample Calibration:** `src/hai/routing/router.py` trains a `DecisionTreeClassifier` on single-class labels (`["symbolic"] * N`), leaks ground-truth `record["category"]` as an input feature, and is bypassed completely by `src/hai/evaluation/ablation.py` (where `"heterogeneous-core"` hardcodes `[experts["symbolic"]]`). `src/hai/calibration/engine.py` fits and evaluates ECE/Brier on the same validation set over deterministic `1.0`/`0.0` outputs without persisting calibrator artifacts.
4. **Undertrained & Config-Ignoring LM Baseline:** `src/hai/models/transformer_smoke.py` ignores `num_key_value_heads`, `precision: fp16`, `gradient_accumulation_steps`, `warmup_ratio`, and `scheduler: cosine` in `configs/models/transformer-baseline.yaml`, and both `evaluate_model` and `evaluate_gru` score only batch `0` (`2,048` tokens) rather than the full validation split.
5. **Broken Toy Baselines (`P18`, `P19`, `P22`, `P24`):** `gnn.py` generates Gaussian features independent of labels (`0.50` random accuracy); `state_space.py` compares a 2,233-param modulo-32 loop against a fresh tiny GRU while `registry.yaml` claims comparison against `GRU-0001`; `fusion.py` hardcodes `"unimodal_baseline_accuracy": 0.5` on a 75%-`False` dataset where `0.75` accuracy equals majority-class guessing; `speech.py` runs 4-class sine-tone classification as `"ASR WER 0.0"`.
6. **Repository Hygiene & Security Gaps:** `torch.load(..., weights_only=False)` executes without prior SHA-256 verification; 13 of 20 `experiments/registry.yaml` commits are pre-squash branch hashes absent from `main`; `SHA256SUMS.txt` fails 28 checks; `scripts/verify-scaffold.py` crashes whenever `P00` is not `ready`; and `src/hai/graphs/` is an empty duplicate stub.

## Decision

Execute a governed two-stage remediation under explicit maintainer authorization before advancing `P25`+:

1. **Stage 1 — Repository Hygiene, Security, Provenance, & Honest Status:**
   - Fix `scripts/verify-scaffold.py`, regenerate/scope integrity manifests (`SHA256SUMS.txt`, `REPO_TREE.txt`), remove empty duplicate `src/hai/graphs/`, enforce pre-load SHA-256 + `safetensors`/`weights_only=True` in `src/hai/common/checkpoints.py`, fix host test ergonomics (`pytest.importorskip("torch", exc_type=ImportError)` and rational-substitution fallback when `z3` is absent on host while preserving Z3 CI tests), reconcile `main_commit` in `experiments/registry.yaml`, and reclassify toy/smoke phases (`P06`, `P07`, `P14`, `P18`, `P19`, `P20`–`P24`) as `passed-smoke-only` while preserving all historical negative/smoke records.

2. **Stage 2 — Core Hybrid Architecture & Real Neuro-Symbolic M2 Remediation (`P06-v2`–`P14-v2`):**
   - Implement the validated architecture from `docs/research/heterogeneous-edge-intelligence-v2.md` under strict scratch-training rules:
     - **Deterministic `TRAIN`-Compiled Sparse Tables (`wtable-lm`) + `FactorEngram`:** Compiled solely from governed `TRAIN` splits (zero external LLM distillation), offloaded to host RAM with basis-level gating (`\sqrt{d_m}` scaling).
     - **8:1 Mamba-2 SSD + Decoupled-RoPE MLA Hybrid Core:** Plain-PyTorch/ROCm chunked 1-SS training + `O(1)` recurrent decode for Mamba-2 SSD alongside matrix-absorbed Decoupled-RoPE MLA, SwiGLU, RMSNorm, BF16/FP16 AMP, cosine warmup, gradient accumulation, and full-split evaluation.
     - **True LIFO-Stack PDA Grammar-Constrained Decoder (`AgentSpec`):** Token-to-string prefix cache over `bpe-8192-v1` guaranteeing valid JSON/formal schemas so neural models participate as first-class `ExpertAdapter`s (both direct answerers and neuro-symbolic word-problem formalizers).
     - **Real M2 Pipeline:** Full 7-category `SymbolicExpert`, leakage-free cost-aware multi-label router, disjoint `VALIDATION-CAL`/`VALIDATION-EVAL` persisted calibration, and genuine `core-objective-v2` ablation comparing `Transformer-MLA`, `Mamba-2 SSD`, `Hybrid 8:1 + FactorEngram/wtable`, `Symbolic-only`, and `Heterogeneous Core`.

## Alternatives Considered

1. **Continue directly into `P25` without fixing M2:** Rejected; builds multimodal routing atop `NotApplicableExpert` stubs and invalidates scientific conclusions (`ADR-0003`).
2. **Import external pretrained checkpoints to boost M2:** Rejected; violates `MASTER_RUNBOOK.md` §3 scratch-training commitment.

## Consequences

- **Positive:** Resolves every broken test, security unpickling risk, provenance mismatch, and M2 interface deadlock while introducing a ROCm-compatible Mamba-2 SSD + MLA + FactorEngram/wtable-lm architecture tailored to 16 GB VRAM / 32 GB DRAM hardware.
- **Negative / Cost:** Requires updating `P06`–`P14` state records to `passed-smoke-only` / `remediating` and running new GPU training baselines (`P06-v2` / `P19-v2`) after human approval.

## Evidence

- [docs/research/heterogeneous-edge-intelligence-v2.md](../research/heterogeneous-edge-intelligence-v2.md)
- [docs/phase-plans/STAGE-1-2-REMEDIATION-PLAN.md](../phase-plans/STAGE-1-2-REMEDIATION-PLAN.md)
- [docs/experiment-reports/P14-core-heterogeneous-ablation-m2-2026-09-14.md](../experiment-reports/P14-core-heterogeneous-ablation-m2-2026-09-14.md)
