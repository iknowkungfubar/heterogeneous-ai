# Security and Safety Model

## Reporting a vulnerability

Please do not open a public issue for a suspected vulnerability. Use GitHub's private vulnerability reporting for this repository when available, or contact the maintainer privately through the GitHub profile. Include a concise impact summary, affected commit or path, reproduction details that do not contain secrets, and any suggested mitigation. Do not include credentials, private data, or live exploit payloads in a public pull request.

## Threats in scope

- Malicious/poisoned datasets and unsafe archive extraction (tar/zip path traversal or symlinks);
- Unsafe model checkpoint deserialization (`pickle` / `torch.load(..., weights_only=False)`);
- Tampered router, calibrator, `wtable-lm`, or benchmark artifacts without checksum verification;
- Prompt injection or ungrounded symbolic/math code execution from model outputs;
- Denial-of-service inputs (oversized expressions or unbounded integer-constraint ranges);
- Unverified model output or edits promoted silently into trusted memory or runtime decoding;
- Protected verification-anchor tampering during automated agent runs;
- Secret leakage or personal host-path exposure into repository files.

## Enforced Controls

1. **Mandatory Checksum & Safe Checkpoint Deserialization (`src/hai/common/checkpoints.py`):**
   - `verify_and_load_checkpoint` enforces SHA-256 verification (via explicit digest, `.sha256` sidecar, or `metadata.json`) **before** importing `torch` tensors or reading `safetensors`. Missing checksums fail closed (`require_checksum=True`).
   - `allow_unsafe_legacy=True` (`weights_only=False`) is explicitly prohibited (`CheckpointSecurityError`) on the governed track; all `.pt` loads use `weights_only=True`.
   - Zero bare `torch.load` calls exist outside `src/hai/common/checkpoints.py`.
2. **Checksum & Traversal Enforcement on Non-Torch Artifacts:**
   - `load_wtable_bank` (`src/hai/memory/wtable.py`) validates single-segment relative `table_file` paths (blocking `..`, `/`, and NUL bytes), enforces `split == "train"`, verifies SHA-256 against `manifest.json`, and loads NumPy arrays with `allow_pickle=False`.
   - `load_router_artifact` (`src/hai/routing/router.py`) and `load_calibrator_artifact` (`src/hai/calibration/engine.py`) require `.sha256` sidecars and verify digests before loading JSON.
3. **Constrained Decoding & Grounded Symbolic Execution:**
   - `PDAConstrainedDecoder` (`src/hai/decoding/pda.py`) restricts `formal_expr` to balanced parentheses and an explicit arithmetic/symbolic character allowlist (blocking shell metacharacters, `;`, quotes, and `__`), and constrains emitted numerals to prompt-grounded literals when enabled.
   - `src/hai/symbolic/reasoning.py` uses strict AST node whitelists (`ast.parse(..., mode="eval")`) with no `eval()`/`exec()`, enforces `MAX_EXPRESSION_LENGTH = 1024` across arithmetic/linear/Boolean parsers, and bounds `solve_integer_constraints` with `MAX_CONSTRAINT_DOMAIN = 10_000`.
4. **Archive & Dataset Ingestion Hardening (`src/hai/data/pipeline.py`):**
   - `validate_archive` blocks `NUL` bytes, absolute paths, `..` traversal, tar symlink/hardlink members, and `.zip` Unix symlink attributes (`0o120000`).
   - Approved acquisition fetches only `roneneldan/TinyStories`, writes raw JSONL at `0444`, and checks repository-relative paths on every manifest reference.
5. **Memory, Edit, & Verification Trust Boundaries:**
   - `VerifiedEditOverlay` rejects unverified `VerifiedEditRecord` insertions (`verified=False`).
   - `MemoryStore` (`src/hai/memory/store.py`) and `GraphStore` (`src/hai/graph/store.py`) isolate `model_output` entries as `untrusted` until independent validation evidence (`validate()` / `validate_entity()` / `validate_relation()`) promotes them to `verified`.
6. **Agent Governance & Verification Anchors:**
   - `.agents/hooks/guard_anchors.py` requires explicit human approval before modifying protected verification anchors (`Makefile`, `pyproject.toml`, `.github/workflows/ci.yml`, `scripts/verify-scaffold.py`, `scripts/check-phase.py`, `.agents/hooks*`, `.agents/rules/verification.md`, `.agents/agents/audit/agent.md`).
   - Services in `compose.yaml` bind MLflow only to `127.0.0.1:5000`. Note: when running `docker compose run --rm hai`, the container receives GPU device mappings and runs as root unless `--user "$(id -u):$(id -g)"` is passed; never execute untrusted code inside it.

## Incident response

If secret/private data or an unverified checkpoint/dataset is committed or logged: stop publication/sync, preserve enough evidence to understand scope, rotate affected credentials, purge using appropriate repository-history procedures, and document the incident without reproducing the secret.
