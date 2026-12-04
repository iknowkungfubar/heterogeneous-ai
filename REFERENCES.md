# Technical References

This file records external upstream documentation, architectural foundations, and internal specifications informing the implementation. Re-check upstream links when intentionally upgrading a pinned dependency.

## Environment & Runtime
- AMD ROCm PyTorch install/container documentation: https://rocm.docs.amd.com/projects/ai-ecosystem/en/latest/frameworks/pytorch/install.html
- AMD ROCm GPU specifications (RX 7900 GRE / gfx1100): https://rocm.docs.amd.com/en/docs-10.0.0/reference/gpu-specs.html
- AMD ROCm container GPU device guidance: https://rocm.docs.amd.com/_/downloads/install-on-linux/en/latest/pdf/
- BabyLM 2026: https://babylm.github.io/
- Hugging Face Tokenizers: https://huggingface.co/docs/tokenizers/
- PyTorch: https://pytorch.org/docs/
- MLflow: https://mlflow.org/docs/latest/

## Architectural & Reasoning Foundations
- Internal Corrected Architecture Specification (`v2`): [`docs/research/heterogeneous-edge-intelligence-v2.md`](docs/research/heterogeneous-edge-intelligence-v2.md)
- Mamba-2 & State-Space Duality (Transformers are SSMs: Dao & Gu, 2024): https://arxiv.org/abs/2405.21060
- DeepSeek Multi-Head Latent Attention (MLA) & Decoupled RoPE (DeepSeek-V2 / V3): https://arxiv.org/abs/2405.04434
- Factored Conditional Memory / N-gram Engram Lookup (`FactorEngram` & `wtable-lm` derivations in [`docs/research/heterogeneous-edge-intelligence-v2.md`](docs/research/heterogeneous-edge-intelligence-v2.md))
- SymPy Symbolic Mathematics: https://www.sympy.org/
- Z3 Theorem Prover (`z3-solver`): https://github.com/Z3Prover/z3

The repository pins runtime versions through [`configs/environments/rocm.yaml`](configs/environments/rocm.yaml) and [`requirements.lock.txt`](requirements.lock.txt) rather than assuming unpinned `latest` packages.
