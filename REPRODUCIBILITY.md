# Reproducibility

A result is not canonical unless another clean environment can reconstruct its configuration, verify all artifact checksums, and load or reproduce the expected outputs.

## Every serious run records

- Experiment ID and hypothesis in [`experiments/registry.yaml`](experiments/registry.yaml) (including negative results and smoke-only statuses);
- `git_commit` (plus `main_commit` when PRs are squash-merged so every record resolves directly on `main`);
- Container image digest and pinned lockfile ([`configs/environments/rocm.yaml`](configs/environments/rocm.yaml), [`requirements.lock.txt`](requirements.lock.txt));
- Python/PyTorch/ROCm versions and GPU/CPU/RAM telemetry (`artifacts/environment/`);
- Dataset manifest path and SHA-256 hash (`data/manifests/`);
- Project tokenizer path and SHA-256 hash (`artifacts/tokenizers/bpe-8192-v1/tokenizer.json`);
- Model, training, routing, and ablation YAML configs (`configs/`);
- Random seed(s) (`1337`, `2027`, `31415` for M2 bootstrap evaluation);
- Checkpoint, `wtable-lm`, router, calibrator, and ablation SHA-256 hashes (via `.sha256` sidecars and `metadata.json`);
- Exact metrics, latency, peak VRAM, active parameters, and conclusion.

## Two-commit git provenance rule

Because [`SHA256SUMS.txt`](SHA256SUMS.txt) hashes repository-tracked metadata including [`experiments/registry.yaml`](experiments/registry.yaml), canonical milestone closes use a clean two-commit sequence:

1. **Commit 1 (code, configs, docs, tests, manifests):** Verify `make check`, `python3 scripts/verify-scaffold.py`, `sha256sum -c SHA256SUMS.txt`, and `audit`, then commit.
2. **Commit 2 (registry provenance binding):** Bind Commit 1's short SHA to `git_commit` and `main_commit` on new registry entries, regenerate `SHA256SUMS.txt`, re-verify checks, and commit so `git status` is empty.

`SHA256SUMS.txt` covers all tracked code, governance, config, manifest, test, and registry files, excluding `REPO_TREE.txt`, `SHA256SUMS.txt`, and Dependabot-managed dependency/CI manifests (`requirements.lock.txt`, `requirements.in`, `pyproject.toml`, `.github/dependabot.yml`, `.github/workflows/ci.yml`) so automated dependency PRs and squash-merges pass `sha256sum -c SHA256SUMS.txt --quiet` without false-positive failures.

## Random seeds & split isolation

- Use explicit seeds for all runs; report `1,000`-iteration percentile-95% bootstrap intervals across `seeds=[1337, 2027, 31415]` for core ablations (`core-m2-v3`).
- `TRAIN` fits neural weights, SFT adapters, `wtable-lm` tables, and `router-v3`. `VALIDATION` is split deterministically into disjoint `validation_cal` and `validation_eval` partitions for calibrator selection (`calibrator-v3`). `TEST` is evaluated **once** after freeze.

## Canonical artifacts

Never overwrite canonical checkpoints or immutable benchmarks:
- Base Stage 2A checkpoints (`tinystories-smoke-v1`): `artifacts/checkpoints/{TMLA-0001,MSSD-0001,HYBR-0001}/checkpoint.pt` + `.sha256`
- Stage 2B SFT checkpoints (`core-objective-v3` `TRAIN`): `artifacts/checkpoints/{TMLA-0001-SFT-V3,MSSD-0001-SFT-V3,HYBR-0001-SFT-V3,HYBR-0001-FORMAL-SFT}/checkpoint.pt` + `.sha256`
- Compiled `TRAIN` tables: `artifacts/wtable/tinystories-v2/{tables.npz,manifest.json}`
- Router / Calibrator / Ablation reports: `artifacts/routers/router-v3/`, `artifacts/calibration/calibrator-v3.json` + `.sha256`, `artifacts/ablations/core-m2-v3.json` + `.sha256`

## Fresh-clone & container verification

1. Host / CI fresh clone (`no ignored artifacts/`): `ruff check`, `python3 scripts/verify-scaffold.py`, `python3 scripts/check-phase.py`, `sha256sum -c SHA256SUMS.txt --quiet`, and `pytest -m 'not gpu and not slow'` (using the deterministic in-memory BPE fallback in `src/hai/decoding/pda.py` when canonical `artifacts/tokenizers/bpe-8192-v1/tokenizer.json` is absent).
2. Pinned ROCm container: `docker compose run --rm hai pytest -m 'not slow' -q` and `docker compose run --rm hai ./scripts/gpu-smoke.sh`.
