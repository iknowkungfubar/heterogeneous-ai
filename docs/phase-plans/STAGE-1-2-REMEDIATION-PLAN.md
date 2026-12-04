# Stage 1 & Stage 2 Remediation Plan (`ADR-0005`)

**Authority:** Explicitly authorized by the project maintainer under `ADR-0005` (`docs/decisions/ADR-0005-core-remediation-and-hybrid-architecture.md`).  
**Reference Architecture:** `docs/research/heterogeneous-edge-intelligence-v2.md`  
**Verification Policy:** `.agents/rules/verification.md` (run `audit` in `MODE: BASELINE` first; after edits run `audit` with `EXPECTED_FILES: [...]` and `APPROVED_ANCHOR_CHANGES: [...]` only where explicitly listed).

---

## Stage 1 — Repository Hygiene, Security, Provenance, & Honest State

Complete all Stage 1 items and pass `audit` before editing neural core modules in Stage 2:

1. **Fix `scripts/verify-scaffold.py` (`APPROVED_ANCHOR_CHANGES` required):**
   - Validate phase graph integrity dynamically (every `ready` phase has all `depends_on` in `passed` or `passed-smoke-only`, and at most one active `ready`/`remediating` root unless authorized by an ADR).
   - Preserve `--fresh` CLI flag for verifying an initial `P00`-only scaffold.

2. **Clean Package Sprawl & Integrity Manifests:**
   - Remove unused empty duplicate package `src/hai/graphs/` (keeping `src/hai/graph/`).
   - Regenerate `REPO_TREE.txt` accurately and scope/update `SHA256SUMS.txt` (or document immutable governance anchors cleanly so `sha256sum -c SHA256SUMS.txt` passes `0` failures).

3. **Centralize Safe Checkpoint Loading (`src/hai/common/checkpoints.py`):**
   - Implement `verify_and_load_checkpoint(path: Path, expected_sha256: str | None = None, *, allow_unsafe_legacy: bool = False)` verifying SHA-256 **before** deserializing, preferring `safetensors` or `torch.load(..., weights_only=True)`.
   - Migrate `transformer_smoke.py`, `gru.py`, `state_space.py`, `vision.py`, `multimodal.py`, `fusion.py`, `audio.py`, `speech.py`, `gnn.py`, and `retrieval/engine.py` to use `checkpoints.py`.

4. **Fix Host Test Ergonomics Without Weakening Tests:**
   - Update `pytest.importorskip("torch", exc_type=ImportError)` in `tests/unit/test_*.py` and `tests/smoke/test_gpu_linear.py` so pytest 9.1 deprecation warnings disappear when host `libaotriton` is unavailable outside the ROCm container.
   - In `src/hai/verification/layer.py` (`_verify_linear_substitution`), verify exact `Fraction` substitution cleanly even when `z3` is not installed on host (`strength="exact_rational"`), while still running Z3 verification when `z3` is installed (`strength="exact"`). Add a dedicated `@pytest.mark.skipif(not HAS_Z3, ...)` test for Z3 solver execution in `tests/unit/test_verification.py` so CI/ROCm Z3 coverage remains strict.

5. **Reconcile Provenance & Honest Phase States:**
   - Add `main_commit` alongside `git_commit` for the 13 squash-merged records in `experiments/registry.yaml` so every entry resolves on `main` (never delete negative or smoke entries).
   - Update `docs/status/phase-state.yaml`: reclassify `P06`, `P07`, `P14`, `P18`, `P19`, `P20`–`P24` to `passed-smoke-only` with clear notes referencing `ADR-0005`, and set Stage 2 remediation active under `ADR-0005`.

**Stage 1 Gate:** `make check` exits `0` on host (`ruff` + all non-torch/non-GPU tests + `scripts/check-phase.py`), `scripts/verify-scaffold.py` exits `0`, `sha256sum -c SHA256SUMS.txt` exits `0`, and `audit` reports `PASS`.

---

## Stage 2 — Hybrid Neural Core & Genuine Neuro-Symbolic M2 Remediation

Implement all modules in pure PyTorch + Python (100% scratch-initialized, zero external weights, `16 GB VRAM / 32 GB DRAM` safe):

1. **Deterministic Compiled Sparse Tables & `FactorEngram`:**
   - `src/hai/memory/wtable.py`: Deterministic compiler built from governed `TRAIN` split only (unigram–5-gram, skip-gram, PMI, and in-context channels), serialized cleanly with manifest + SHA-256 hash.
   - `src/hai/models/factor_engram.py`: Basis-level gated `FactorEngram` module matching corrected Eqs. (6)–(10) ($D \in \mathbb{R}^{s \times d_m}$, $Q \in \mathbb{R}^{d \times d_m}$, $\sqrt{d_m}$ scaling, causal depthwise `Conv1D`, value projection $V \in \mathbb{R}^{d \times d_m}$).

2. **AMD ROCm-Native Hybrid Sequence Core (`Mamba-2 SSD` + `Decoupled-RoPE MLA`):**
   - `src/hai/models/mla.py`: Multi-Head Latent Attention with compressed $c_t^{KV}$, Decoupled RoPE $k_t^R$, and inference-time matrix absorption (Eqs. 3–4).
   - `src/hai/models/mamba2_ssd.py`: Plain-PyTorch/ROCm Mamba-2 SSD implementing chunked causal lower-triangular 1-SS matmul for training (Eqs. 1–2) and $\mathcal{O}(1)$ recurrent step decoding.
   - `src/hai/models/hybrid_core.py`: Unified configurable sequence backbone supporting `transformer_mla`, `mamba2_ssd`, and `hybrid_8_1` (plus optional `FactorEngram` + `wtable-lm` logit gating) with SwiGLU, RMSNorm, BF16/FP16 AMP, cosine LR + warmup, gradient accumulation, and **full-split** validation loss/perplexity evaluation (fixing `batch 0`-only evaluation in `transformer_smoke.py` and `gru.py`).

3. **True LIFO-Stack PDA Constrained Decoder (`AgentSpec`):**
   - `src/hai/decoding/pda.py`: Token-to-string prefix cache over `bpe-8192-v1`, true per-request LIFO stack automaton constraining generation to valid JSON/formal schemas (`{"answer": ...}` or `{"formal_expr": ...}`), plus structure-isolated speculative draft cache with corrected Eqs. (14)–(16) budgeting ($g(c, 0) = 0$, no double-division by $bz$).

4. **Protocol Integration & Honest Objective Benchmark (`core-objective-v2`):**
   - `src/hai/experts/protocol.py`: Wire all 7 symbolic operations into `SymbolicExpert`; replace `NotApplicableExpert` stubs with real neural `ExpertAdapter` wrappers using PDA-constrained decoding (direct neural answering + neuro-symbolic word-problem formalization into SymPy/Z3).
   - `src/hai/evaluation/benchmark.py`: Add `core-objective-v2` governed benchmark (`configs/benchmarks/core-v2.yaml`) including:
     - diverse multi-phrasal natural-language classification & story recall (no `"bright kind helpful"` 2-string trick),
     - natural-language math/logic/constraint/graph word problems requiring formalization (where `Symbolic-only` fails on prose and `Neural-only` fails on exact arithmetic/constraints, testing genuine neuro-symbolic synergy).

5. **Leakage-Free Routing, Held-Out Calibration, & End-to-End M2 Ablation (`P14-v2`):**
   - `src/hai/routing/router.py`: Remove `record["category"]` input leakage; extract prompt/lexical/embedding features only; train multi-label/cost-aware router on empirical `TRAIN` specialist utility.
   - `src/hai/calibration/engine.py`: Split `VALIDATION` deterministically into `validation_cal` (fit temperature/isotonic calibrator + persist JSON artifact) and `validation_eval` (measure held-out ECE/Brier/selective accuracy).
   - `src/hai/evaluation/ablation.py`: Wire real `router` + `calibrator` + `verifier` + `consensus` into `core-m2-v2` ablation (comparing `Transformer-MLA`, `Mamba-2 SSD`, `Hybrid-8:1 + FactorEngram/wtable`, `Symbolic-only`, `Heterogeneous Core`, and `All Experts`) with bootstrap 95% CIs, latency, and active parameters.
   - **Human Approval Gate:** Complete all CPU unit/smoke tests and `audit` verification first; **stop and ask the user for approval** before launching any long ROCm GPU training runs (`P06-v2` / `P19-v2` / `P14-v2`).
