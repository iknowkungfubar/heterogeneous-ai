---
trigger: model_decision
description: "Sandboxed verification gate for running lint, typecheck, build, and test commands in this repository."
---

# Repository Verification Lifecycle

Follow this deterministic verification workflow for every code, configuration, or schema change in `heterogeneous-ai`:

1. **Single Deterministic Script:**
   - Route all CPU lint, unit-test, and phase-status verification through `make check` (which executes `ruff`, `pytest -m 'not gpu and not slow'`, and `scripts/check-phase.py` with strict non-zero exit codes).
   - Run ROCm/GPU checks inside the pinned container (`docker compose run --rm hai make check` / `make gpu-smoke`) when GPU runtime verification is in scope.

2. **Baseline Recording:**
   - Before non-trivial refactors, multi-file edits, or bug fixes, invoke the `audit` subagent with `MODE: BASELINE` to record pre-existing pass/skip/fail counts and environment state.

3. **Post-Edit Verification Contract:**
   - After completing edits, invoke `audit` via `invoke_subagent` and explicitly pass `EXPECTED_FILES: [...]` listing every modified and newly created untracked file.
   - Only pass `APPROVED_ANCHOR_CHANGES: [...]` when the user explicitly authorized editing a protected verification/anchor file.

4. **Bounded Root-Cause Retry Graph:**
   - On `FAIL`, group errors by shared root cause and iterate at most **2** repair attempts per root cause.
   - On failure #3 for the same root cause, stop immediately and escalate to the Gemini 4 Carbon Advisor gate (or recommend `/boost`) instead of patching blindly.

5. **Parallel Write Merge Rule:**
   - Any `/run-workflow` editing code in this repository must use `workspace="branch"` for disjoint parallel edits (or sequential edges for shared files), merge sequentially with human review on conflicts, and run `audit` only after all branches are merged.

6. **Frozen Rules:**
   - Never weaken tests, assertions, typecheck strictness, linters, schemas, or verification scripts to force a passing audit.
