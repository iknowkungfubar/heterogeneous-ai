# Architecture

## System concept

The system is a modular cognitive architecture combining an efficient scratch-trained hybrid neural core with external compiled memory tables, grammar-constrained decoding, deterministic symbolic tools, explicit memory/graph stores, per-specialist calibration, and cost-aware routing. See [docs/research/heterogeneous-edge-intelligence-v2.md](docs/research/heterogeneous-edge-intelligence-v2.md) for the mathematical derivations.

```text
Prompt / Task Input (text or untagged graph / image / VQA / waveform JSON)
    │
    ▼
Leakage-Free Multimodal Task Router (router-v4, 33 structural/text/acoustic features + OOD z-score gate)
    │
    ├──► core_experts: SymbolicExpert, WTableLanguageExpert, NeuroSymbolicFormalizerExpert,
    │                  PDANeuralSequenceExpert (hybrid-8-1, mamba2-ssd, transformer-mla)
    ├──► stage3_experts: gnn-v2 (RelationalGNN), vision-v2 (ConvStemViT), visual-fusion-v2 (FusionModelV2),
    │                    audio-v2 (AudioConformerTiny), speech-asr-v2 (CTCAudioASR)
    ├──► world_model: world-model-v1 (GridWorldTransitionNet + WorldModelSimulator, provenance="simulation")
    ├──► planning: BFS / A* / batched world-model-search + Counterfactual API (P27, passed)
    ├──► rl_orchestration: OrchestrationEnv + OrchestrationPolicyGuard + xgboost-router-v1 (retained default) / rl-router-v1 (P28, passed)
    └──► [Future M8-M9] Continual Learning (P29, ready), Lifecycle (P30+)
    │
    ▼
LIFO-Stack PDA Constrained Decoder (bpe-8192-v1 TokenPrefixMap, AgentSpec draft cache)
    │
    ▼
Independent Verifier (Z3 / rational / operand grounding / VerifiedEditOverlay)
    │
    ▼
Per-Specialist Held-Out Calibrator (calibrator-v3, validation_cal -> validation_eval)
    │
    ▼
Monotonic Evidence-Hierarchy Consensus → Verified / Calibrated Answer or Abstain
    │
    ▼
MemoryStores (working / episodic / semantic / procedural SQLite) + GraphStore + HNSW Retrieval
```

## Architectural principles

1. **Typed boundaries.** Specialists communicate strictly via versioned `ExpertResult`, `EvidenceRef`, and `Representation` schemas (`src/hai/common/schema.py`).
2. **Independent evidence.** Exact verification (`exact`, `exact_rational`, `exact_formalized`) outranks unverified agreement (`calibrated_model`).
3. **Externalized knowledge.** Deterministic `TRAIN`-compiled statistical tables (`wtable-lm`), `VerifiedEditOverlay` edits, explicit SQLite memory stores (`src/hai/memory/store.py`), and knowledge graphs (`src/hai/graph/store.py`) offload discrete factual memorization from neural weights.
4. **No label leakage.** Routers and specialists never read benchmark `category` or ground-truth metadata at inference/evaluation time.
5. **ROCm-native scratch training.** Sequence cores execute in pure PyTorch/ROCm (`bf16` AMP, cosine warmup, gradient accumulation) inside `16 GB` VRAM without CUDA-only compiled kernels.
6. **Lazy/minimal routing.** `router-v3` invokes `1.222` experts/request on `core-objective-v3` (`11.30M` active parameters vs `100.30M` for `all-experts`), and `router-v4` invokes `0.996` experts/request across all `11` multimodal specialists on `multimodal-routing-v1` (`1.32M` active parameters vs `17.68M` for `modality-rule`/`all-experts`).
7. **Verification first.** Grammar constraints (LIFO PDA + prompt-grounded numbers) and symbolic solvers (SymPy/Z3) constrain generation and verify solutions deterministically whenever applicable.

## Implemented Core M2-v3 Components

### Hybrid Sequence Backbone (`src/hai/models/`)
- **Multi-Head Latent Attention (`mla.py`):** Compresses keys/values into low-rank latent vectors `c_t^{KV}` with decoupled shared RoPE keys `k_t^R` and matrix absorption (`W_UQ^T W_UK`, `W_UV W_O^T`) for low-memory KV caching and step decoding.
- **Mamba-2 State-Space Duality (`mamba2_ssd.py`):** Block-decomposed causal 1-semiseparable dual matmul training paired with `O(1)`-memory recurrent step inference, verified in `bf16` on AMD RDNA3 (`RX 7900 GRE`).
- **FactorEngram (`factor_engram.py`):** Shared basis dictionary `D in R^{s x d_m}` indexed by causal N-gram rolling hashes with `sqrt(d_m)` basis gating and causal depthwise Conv1D, offloadable to host RAM.
- **Unified Core (`hybrid_core.py`):** `HybridSequenceModel` supporting `transformer_mla`, `mamba2_ssd`, and `hybrid_8_1` (`8:1` Mamba-2 : MLA + `FactorEngram` + `WTableLogitFusion`), `sft_adapt_hybrid_model` (`direct_answer` & `formalizer` schemas), and full-split validation perplexity evaluation.

### Deterministic Compiled Memory (`src/hai/memory/wtable.py`)
- **`WTableBank`:** `18`-channel deterministic table bank (`14` static `TRAIN`-compiled channels: unigrams through 5-grams, skip-grams, bidirectional/window PMI + `4` in-context dynamic channels) stored in `allow_pickle=False` `.npz` archives (`1.32 MB` for TinyStories `TRAIN` `17.2M` tokens) with SHA-256 manifest verification.
- **`VerifiedEditOverlay`:** Runtime fact-injection overlay that rejects unverified edit records and tracks multi-token continuations via explicit `_EditCursor`.

### Grammar-Constrained Decoding (`src/hai/decoding/pda.py`)
- **`PDAConstrainedDecoder`:** Per-request immutable LIFO-stack PDA (`Root`, `JsonObject`, `JsonArray`, `JsonString`, `ParenGroup`) over cached `TokenPrefixMap` (`bpe-8192-v1`, with deterministic in-memory BPE fallback for CI clones without ignored artifacts). Enforces balanced parentheses inside `formal_expr`, blocks arbitrary code tokens, constrains numeric literals in `formalizer` mode to prompt-grounded numbers, and budgets speculative drafts with `StructureIsolatedDraftCache`.

### Routing, Verification, Calibration & Consensus
- **Routers (`src/hai/routing/router.py`):** `TRAIN`-only L2-regularized multi-label logistic routers with OOD max-`z` abstention and SHA-256 sidecar enforcement: `router-v3` (`17` text features across `6` `core_experts`) and `router-v4` (`33` text, JSON-structural, and acoustic-waveform features across all `11` `all_experts` with untagged dispatch).
- **Verification (`src/hai/verification/layer.py`):** Independent verification using Z3 (`strength="exact"`), Python `Fraction` (`exact_rational`), operand-grounded formal execution (`exact_formalized`), and consensus conflict detection. `evidence_hierarchy_consensus` supports `preserve_formalized_confidence=True` (`EVALUATION.md` §1, enabled in `P25`) so `exact_formalized` retains its calibrated formalization probability instead of forcing `1.0`.
- **Calibration (`src/hai/calibration/engine.py`):** Disjoint `validation_cal` / `validation_eval` split fitting **per-specialist** (`calibrator-v3` + `calibrator-v4` for `speech-asr-v2`, `calibrators_by_expert`) temperature, logistic, and isotonic curves with mandatory `.sha256` sidecars.
- **Monotonic Consensus (`verification/layer.py`):** Ranks unverified candidate groups by `(max_conf, support_count, mean_conf)` so independent specialist agreement never dilutes a strong specialist below the confidence threshold.

## Explicit Memory, Retrieval, Graph & Stage 3–4 Components
- **Retrieval (`src/hai/retrieval/engine.py`):** Scratch-trained dual encoder + HNSW index + lexical hybrid retrieval (`P15`, `passed`).
- **Memory & Knowledge Graph (`src/hai/memory/store.py`, `src/hai/graph/store.py`):** SQLite stores separating `working`, `episodic`, `semantic`, and `procedural` memories with explicit trust labels (`untrusted`, `candidate`, `verified`) and conflict linking (`P16`–`P17`, `passed`).
- **Stage 3 Graph, Vision, Multimodal, Audio, & Speech Specialists (`P18-v2`, `P20-v2`–`P24-v2`, `passed`):** Inductive 3-layer residual `RelationalGNN` (`gnn.py`), `ConvStemViT` (`vision.py`), `SceneImageTextModel` (`multimodal.py`), `FusionModelV2` (`fusion.py`), `LogMelFrontend` + `AudioConformerTiny` (`audio.py`), and `CTCAudioASR` / `SpeechTextAlignmentV2` (`speech.py`), exposed through SHA-256-verified `stage3_experts` (`GraphNeuralExpert`, `VisionExpert`, `VisualReasoningExpert`, `AudioExpert`, `SpeechASRExpert`) and combined via `all_experts` in `src/hai/experts/protocol.py`.
- **Unified Multimodal Orchestration (`P25`, `passed`, `src/hai/evaluation/multimodal_benchmark.py`, `src/hai/evaluation/multimodal_system.py`):** End-to-end untagged benchmark generation, calibration, and comparison against `modality-rule`, `all-experts`, and empirical baselines under `ADR-0008`.
- **World Model & Simulation Boundary (`P26`, `passed`, `src/hai/world/`):** Pure-Python/NumPy layout-disjoint deterministic `GridWorldEnv` (`gridworld-v1`, BFS-solvable) paired with scratch `GridWorldTransitionNet` (`world-model-v1`, `1,037,194` params) and controlled `LatentJEPAWorldModel` (`world-jepa-v1`) evaluated across horizons `H ∈ {1, 2, 5, 10}` (`src/hai/world/rollouts.py`), exposed through SHA-256-verified `WorldModelSimulator` / `WorldModelExpert` (`src/hai/world/simulator.py`) enforcing `provenance: "simulation"` on 100% of predicted outputs (`ADR-0009`).
- **Planning & Counterfactual Reasoning (`P27`, `passed`, `src/hai/planning/`):** Pure-Python exact `BFS` / admissible Manhattan `A*` / `random-walk` + exact `GridWorldEnv` execution verifier (`search.py`), batched uncertainty-aware `world-model-search` (`world_search.py`, supporting batched `horizon=1` state search for `world-model-v1` and native continuous-latent rollouts for `world-jepa-v1` with calibrated confidence gating `tau = 0.70` and clean abstention), structured action/state-intervention counterfactual API (`counterfactual.py`), and unified evaluation harness (`evaluate.py`, `hai plan evaluate|counterfactual`) under `ADR-0010`.
- **Compute-Aware RL Orchestration (`P28`, `passed`, `src/hai/reinforcement/`):** Sandboxed finite-action orchestration MDP (`OrchestrationEnv`, `|A| = 13`, `OBS_DIM = 72`), strict safety shield (`OrchestrationPolicyGuard`, OOD/JSON/error shielding, zero shell/eval/subprocess), lazy-CUDA 3-seed masked PPO (`rl-router-v1`, `18,510` params, SHA-256 + `weights_only=True` checkpoints + offline NumPy weights), and fair `TRAIN`-fitted gradient-boosted baseline (`xgboost-router-v1`, retained default under `ADR-0011` honest promotion rule; `rl_promoted: false`).
- **Planned (`P29`–`P35`):** Continual learning & regression protection (`P29`, now `ready`), and local HTTP service (`src/hai/serving/`).
