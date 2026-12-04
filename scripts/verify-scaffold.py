#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]

REQUIRED = [
    "MASTER_RUNBOOK.md",
    "AGENTS.md",
    "ARCHITECTURE.md",
    "RESEARCH_PLAN.md",
    "DATA.md",
    "EVALUATION.md",
    "SECURITY.md",
    "REPRODUCIBILITY.md",
    "docs/task-graph.yaml",
    "docs/status/phase-state.yaml",
    "experiments/registry.yaml",
]

VALID_STATUSES = frozenset(
    {
        "passed",
        "passed-negative-result",
        "passed-smoke-only",
        "remediating",
        "ready",
        "blocked",
    }
)
SATISFIED_DEPENDENCY_STATUSES = frozenset(
    {"passed", "passed-smoke-only", "passed-negative-result"}
)


def fail(message: str) -> None:
    print(f"ERROR: {message}", file=sys.stderr)
    raise SystemExit(1)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify repository scaffold and phase graph.")
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Verify an initial P00-only scaffold where only P00 is ready.",
    )
    args = parser.parse_args(argv)

    for rel in REQUIRED:
        if not (ROOT / rel).is_file():
            fail(f"missing required file: {rel}")

    graph = yaml.safe_load((ROOT / "docs/task-graph.yaml").read_text(encoding="utf-8"))
    state = yaml.safe_load((ROOT / "docs/status/phase-state.yaml").read_text(encoding="utf-8"))
    phases = graph["phases"]
    state_phases = state["phases"]
    if set(phases) != set(state_phases):
        fail("task graph and phase-state phase IDs differ")

    for pid, info in phases.items():
        plan = ROOT / info["plan"]
        if not plan.is_file():
            fail(f"{pid} references missing phase plan: {info['plan']}")
        for dep in info.get("depends_on", []):
            if dep not in phases:
                fail(f"{pid} has unknown dependency {dep}")
        status = state_phases[pid].get("status")
        if status not in VALID_STATUSES:
            fail(f"{pid} has invalid status: {status!r}")

    if args.fresh:
        ready = [pid for pid, info in state_phases.items() if info["status"] == "ready"]
        if ready != ["P00"]:
            fail(f"fresh scaffold should have only P00 ready; found {ready}")
        print(f"OK: {len(phases)} phases, all plans/dependencies resolve, P00 is ready.")
        return 0

    remediation_adr = state.get("remediation_adr")
    has_valid_adr = isinstance(remediation_adr, str) and (ROOT / remediation_adr).is_file()
    if remediation_adr is not None and not has_valid_adr:
        fail(f"remediation_adr not found: {remediation_adr}")

    for pid, info in state_phases.items():
        if info["status"] == "ready":
            unmet = [
                dep
                for dep in info.get("depends_on", [])
                if state_phases[dep]["status"] not in SATISFIED_DEPENDENCY_STATUSES
            ]
            if unmet:
                fail(f"{pid} is ready with unsatisfied dependencies: {unmet}")

    active = [
        pid
        for pid, info in state_phases.items()
        if info["status"] in {"ready", "remediating"}
    ]
    if len(active) > 1 and not has_valid_adr:
        fail(f"multiple active ready/remediating phases without remediation_adr: {active}")

    all_passed = all(info["status"] == "passed" for info in state_phases.values())
    is_remediating = state.get("status") == "remediating" and has_valid_adr
    if not active and not is_remediating and not all_passed:
        fail("no active ready/remediating phase and repository is neither remediating nor complete")

    print(
        f"OK: {len(phases)} phases, all plans/dependencies resolve, "
        f"status={state.get('status')}, active={active or ['remediating']}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

