#!/usr/bin/env python3
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

PROTECTED_PATHS = frozenset(
    {
        "Makefile",
        "pyproject.toml",
        ".github/workflows/ci.yml",
        "scripts/verify-scaffold.py",
        "scripts/check-phase.py",
        ".agents/hooks.json",
        ".agents/hooks/guard_anchors.py",
        ".agents/rules/verification.md",
        ".agents/agents/audit/agent.md",
    }
)


def _emit(decision: str, reason: str | None = None) -> int:
    payload: dict[str, str] = {"decision": decision}
    if reason:
        payload["reason"] = reason
    sys.stdout.write(json.dumps(payload) + "\n")
    return 0


def _repo_root() -> Path:
    try:
        output = subprocess.check_output(
            ["git", "rev-parse", "--show-toplevel"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        if output:
            return Path(output).resolve()
    except Exception:
        pass
    return Path(__file__).resolve().parents[2]


def _extract_target(payload: dict) -> str | None:
    tool_call = payload.get("toolCall")
    if isinstance(tool_call, dict):
        args = tool_call.get("args")
        if isinstance(args, dict):
            for key in ("Path", "TargetFile", "path", "target_file", "file_path"):
                value = args.get(key)
                if isinstance(value, str) and value.strip():
                    return value.strip()

    tool_input = payload.get("tool_input")
    if isinstance(tool_input, dict):
        for key in ("TargetFile", "Path", "path", "target_file", "file_path"):
            value = tool_input.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()

    return None


def main() -> int:
    try:
        raw = sys.stdin.read()
        payload = json.loads(raw)
        if not isinstance(payload, dict):
            return _emit("force_ask", "Hook input parse error; manual confirmation required.")
        target = _extract_target(payload)
        if not target:
            return _emit("force_ask", "Hook input parse error; manual confirmation required.")

        repo_root = _repo_root()
        cwd_raw = payload.get("cwd")
        base_dir = (
            Path(cwd_raw).resolve()
            if isinstance(cwd_raw, str) and cwd_raw.strip()
            else repo_root
        )
        target_path = Path(target)
        resolved = (target_path if target_path.is_absolute() else base_dir / target_path).resolve()

        try:
            rel = resolved.relative_to(repo_root).as_posix()
        except ValueError:
            return _emit("allow")

        if rel in PROTECTED_PATHS or rel.startswith(".agents/hooks/"):
            return _emit(
                "force_ask",
                f"Protected verification/anchor file ({rel}) requires explicit human approval.",
            )
        return _emit("allow")
    except Exception:
        return _emit("force_ask", "Hook input parse error; manual confirmation required.")


if __name__ == "__main__":
    raise SystemExit(main())
