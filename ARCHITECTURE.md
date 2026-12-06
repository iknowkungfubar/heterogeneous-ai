# Architecture

## System concept

The system is a modular cognitive architecture combining an efficient scratch-trained hybrid neural core with external compiled memory tables, grammar-constrained decoding, deterministic symbolic tools, explicit memory/graph stores, per-specialist calibration, and cost-aware routing. See [docs/research/heterogeneous-edge-intelligence-v2.md](docs/research/heterogeneous-edge-intelligence-v2.md) for the mathematical derivations.

```text
Prompt / Task Input
    │
    ▼
Leakage-Free Task Router (router-v3, prompt-derived features + OOD z-score gate)
    │
    ├──► SymbolicExpert (7 deterministic domains + SymPy / Z3 substitution)
    ├──► WTableLanguageExpert (18-channel TRAIN-compiled WTableBank + in-context channels)
    ├──► NeuroSymbolicFormalizerExpert (HYBR-0001-FORMAL-SFT + grounded-number BPE PDA -> Symbolic)
    ├──► PDANeuralSequenceExpert: hybrid-8-1 (8x Mamba-2 SSD + 1x MLA + FactorEngram + wtable)
    ├──► PDANeuralSequenceExpert: mamba2-ssd / transformer-mla
    └──► [Smoke-only / Future M3-M9] GNN (P18), Vision/Audio/Fusion (P20-P24), World/RL (P25+)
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
6. **Lazy/minimal routing.** `router-v3` invokes `1.222` experts/request on average on `core-objective-v3` (`11.30M` active parameters vs `100.30M` for `all-experts`).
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
- **Router (`src/hai/routing/router.py`):** `TRAIN`-only L2-regularized multi-label logistic router using `17` prompt-derived features, OOD max-`z` abstention, and SHA-256 sidecar enforcement.
- **Verification (`src/hai/verification/layer.py`):** Independent verification using Z3 (`strength="exact"`), Python `Fraction` (`exact_rational`), operand-grounded formal execution (`exact_formalized`), and consensus conflict detection.
- **Calibration (`src/hai/calibration/engine.py`):** Disjoint `validation_cal` / `validation_eval` split fitting **per-specialist** (`calibrators_by_expert`) temperature, logistic, and isotonic curves with mandatory `.sha256` sidecars.
- **Monotonic Consensus (`verification/layer.py`):** Ranks unverified candidate groups by `(max_conf, support_count, mean_conf)` so independent specialist agreement never dilutes a strong specialist below the confidence threshold.

## Explicit Memory, Retrieval, Graph & Pending Stage 3 Components
- **Retrieval (`src/hai/retrieval/engine.py`):** Scratch-trained dual encoder + HNSW index + lexical hybrid retrieval (`P15`, `passed`).
- **Memory & Knowledge Graph (`src/hai/memory/store.py`, `src/hai/graph/store.py`):** SQLite stores separating `working`, `episodic`, `semantic`, and `procedural` memories with explicit trust labels (`untrusted`, `candidate`, `verified`) and conflict linking (`P16`–`P17`, `passed`).
- **Stage 3 Graph, Vision, Multimodal, Audio, & Speech Specialists (`P18-v2`, `P20-v2`–`P24-v2`, `passed`):** Inductive 3-layer residual `RelationalGNN` (`gnn.py`), `ConvStemViT` (`vision.py`), `SceneImageTextModel` (`multimodal.py`), `FusionModelV2` (`fusion.py`), `LogMelFrontend` + `AudioConformerTiny` (`audio.py`), and `CTCAudioASR` / `SpeechTextAlignmentV2` (`speech.py`), exposed through SHA-256-verified `stage3_experts` (`GraphNeuralExpert`, `VisionExpert`, `VisualReasoningExpert`, `AudioExpert`, `SpeechASRExpert`) in `src/hai/experts/protocol.py`.
- **Planned (`P25`–`P35`):** Unified multimodal routing (`P25`, now `ready`), world model (`src/hai/world/`), planner (`src/hai/planning/`), constrained RL (`src/hai/reinforcement/`), and local HTTP service (`src/hai/serving/`).
