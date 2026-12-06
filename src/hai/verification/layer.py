from __future__ import annotations

import importlib.util
import re
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction

from hai.common.schema import ExpertResult
from hai.experts.protocol import execute_formal_spec, infer_formal_spec
from hai.symbolic.reasoning import (
    SymbolicError,
    deterministic_bfs,
    evaluate_boolean,
    exact_arithmetic,
    solve_integer_constraints,
)

HAS_Z3 = importlib.util.find_spec("z3") is not None


@dataclass(frozen=True)
class VerificationResult:
    task_id: str
    status: str
    strength: str
    reason: str
    evidence: dict[str, object]

    @property
    def passed(self) -> bool:
        return self.status == "verified"


def _verify_linear_substitution(prompt: str, candidate: object) -> tuple[bool, str, str]:
    match = re.fullmatch(r"([+-]?[0-9.]*)\*?x\s*([+-]\s*[0-9.]+)?\s*=\s*(.+)", prompt)
    if not match:
        return False, "rejected", "equation does not match the supported linear form"
    coefficient_text = match.group(1)
    coefficient = Fraction(
        1 if coefficient_text in ("", "+") else -1 if coefficient_text == "-" else coefficient_text
    )
    constant = Fraction((match.group(2) or "0").replace("+", "").replace(" ", ""))
    candidate_fraction = Fraction(str(candidate))
    left_value = coefficient * candidate_fraction + constant
    right_value = Fraction(exact_arithmetic(match.group(3)).value)
    rational_passed = left_value == right_value
    try:
        import z3
    except ImportError:
        return (
            rational_passed,
            "exact_rational" if rational_passed else "rejected",
            f"exact rational substitution: {left_value} == {right_value}",
        )
    solver = z3.Solver()
    variable = z3.Real("x")
    solver.add(
        variable == z3.RealVal(f"{candidate_fraction.numerator}/{candidate_fraction.denominator}"),
        z3.RealVal(str(coefficient)) * variable + z3.RealVal(str(constant))
        == z3.RealVal(f"{right_value.numerator}/{right_value.denominator}"),
    )
    solver_passed = solver.check() == z3.sat
    passed = solver_passed and rational_passed
    return (
        passed,
        "exact" if passed else "rejected",
        f"Z3 substitution: {left_value} == {right_value}",
    )


def _verify_constraints(prompt: str, candidate: object) -> tuple[bool, str]:
    parts = [part.strip() for part in prompt.split("<=")]
    if len(parts) != 3:
        return False, "constraint prompt must have lower <= x <= upper"
    lower, upper = int(parts[0]), int(parts[2])
    expected = tuple(range(lower, upper + 1))
    actual = tuple(int(value) for value in candidate)
    solve_integer_constraints(lower, upper, ((">=", lower), ("<=", upper)))
    return actual == expected, f"bounded-domain enumeration: {actual}"


def _verify_graph_path(prompt: str, candidate: object) -> tuple[bool, str]:
    stripped = prompt.strip()
    if stripped.startswith("edges:") and "; path " in stripped:
        edges_part, route_part = stripped.split("; path ", maxsplit=1)
        adj: dict[str, set[str]] = defaultdict(set)
        edge_set: set[tuple[str, str]] = set()
        for edge in edges_part.removeprefix("edges:").strip().split(","):
            src, dst = (p.strip() for p in edge.strip().split("->", maxsplit=1))
            adj[src].add(dst)
            adj.setdefault(dst, set())
            edge_set.add((src, dst))
        parts = route_part.strip().split()
        start, goal = parts[0], parts[2]
        shortest = deterministic_bfs(
            {k: tuple(sorted(v)) for k, v in adj.items()}, start, goal
        ).value
        actual = list(candidate)
        actual_edges = (
            set(zip(actual, actual[1:], strict=False)) if len(actual) > 1 else set()
        )
        valid = (
            actual[:1] == [start]
            and actual[-1:] == [goal]
            and len(actual) == len(set(actual))
            and actual_edges.issubset(edge_set)
            and len(actual) == len(shortest)
        )
        return valid, f"shortest graph path checked: {actual_edges}"

    route, middle = stripped.split(" via ")
    _, start, _, goal = route.split()
    nodes = [] if middle == "none" else middle.split(",")
    expected = [start, *nodes, goal]
    actual = list(candidate)
    edges = set(zip(expected, expected[1:], strict=False))
    actual_edges = (
        set(zip(actual, actual[1:], strict=False)) if len(actual) > 1 else set()
    )
    valid = (
        actual[:1] == [start]
        and actual[-1:] == [goal]
        and len(actual) == len(set(actual))
        and actual_edges.issubset(edges)
    )
    return valid, f"path edges checked: {actual_edges}"


def _verify_sequence(prompt: str, candidate: object) -> tuple[bool, str]:
    values = [int(part.strip()) for part in prompt.removesuffix(", ?").split(",")]
    differences = [right - left for left, right in zip(values, values[1:], strict=False)]
    expected = values[-1] + differences[-1]
    return int(candidate) == expected and len(set(differences)) == 1, (
        f"constant difference: {differences[-1]}"
    )


def _grounding_numbers_match(prompt: str, formal_expr: str) -> bool:
    """Verify every numeric literal in formal_expr appears in the prompt (blocks 1+1 cheats)."""
    prompt_nums = set(re.findall(r"\d+(?:\.\d+)?", prompt))
    expr_nums = set(re.findall(r"\d+(?:\.\d+)?", formal_expr))
    return expr_nums.issubset(prompt_nums)


def verify_candidate(
    task_id: str, category: str, prompt: str, candidate: object
) -> VerificationResult:
    strength = "exact"
    try:
        if category == "arithmetic":
            expected = exact_arithmetic(prompt).value
            passed, reason = str(candidate) == expected, f"exact arithmetic: {expected}"
        elif category == "linear_equations":
            passed, strength, reason = _verify_linear_substitution(prompt, candidate)
        elif category == "boolean_logic":
            expected = evaluate_boolean(prompt).value
            passed, reason = candidate == expected, f"Boolean evaluation: {expected}"
        elif category == "constraints":
            passed, reason = _verify_constraints(prompt, candidate)
        elif category == "graph_paths":
            passed, reason = _verify_graph_path(prompt, candidate)
        elif category == "deterministic_sequences":
            passed, reason = _verify_sequence(prompt, candidate)
        elif category == "language_classification":
            if prompt.startswith(("bright", "dark")):
                expected = "positive" if prompt.startswith("bright") else "negative"
                passed, reason = candidate == expected, f"lexical class: {expected}"
            else:
                return VerificationResult(
                    task_id,
                    "unverified_neural",
                    "calibrated_model",
                    "natural language classification has no deterministic oracle",
                    {"category": category, "candidate": candidate},
                )
        else:
            return VerificationResult(task_id, "not_applicable", "none", "unsupported category", {})
    except (TypeError, ValueError, IndexError, KeyError, SymbolicError) as exc:
        return VerificationResult(task_id, "rejected", "rejected", str(exc), {})
    return VerificationResult(
        task_id,
        "verified" if passed else "rejected",
        strength if passed else "rejected",
        reason,
        {"category": category, "candidate": candidate},
    )


def verify_inference_result(prompt: str, result: ExpertResult) -> VerificationResult:
    """Verify an ExpertResult strictly from prompt + result (zero category/answer leakage)."""
    if result.status != "ok" or result.answer is None:
        return VerificationResult(
            result.task_id, "not_applicable", "none", f"expert status: {result.status}", {}
        )

    spec = infer_formal_spec(prompt)
    if spec is not None:
        op, formal_expr = spec
        if op == "linear_equations":
            try:
                passed, strength, reason = _verify_linear_substitution(formal_expr, result.answer)
            except (TypeError, ValueError, SymbolicError) as exc:
                return VerificationResult(result.task_id, "rejected", "rejected", str(exc), {})
            return VerificationResult(
                result.task_id,
                "verified" if passed else "rejected",
                strength if passed else "rejected",
                reason,
                {"op": op, "candidate": result.answer},
            )
        if op == "graph_paths":
            try:
                passed, reason = _verify_graph_path(formal_expr, result.answer)
            except (TypeError, ValueError, SymbolicError) as exc:
                return VerificationResult(result.task_id, "rejected", "rejected", str(exc), {})
            return VerificationResult(
                result.task_id,
                "verified" if passed else "rejected",
                "exact" if passed else "rejected",
                reason,
                {"op": op, "candidate": result.answer},
            )
        try:
            expected = execute_formal_spec(op, formal_expr).value
        except SymbolicError as exc:
            return VerificationResult(result.task_id, "rejected", "rejected", str(exc), {})
        passed = result.answer == expected or str(result.answer) == str(expected)
        return VerificationResult(
            result.task_id,
            "verified" if passed else "rejected",
            "exact" if passed else "rejected",
            f"exact {op}: {expected}",
            {"op": op, "candidate": result.answer},
        )

    # Neuro-symbolic formalization verification (operand grounding + deterministic execution)
    formal_op = result.metadata.get("formal_op")
    formal_expr = result.metadata.get("formal_expr")
    if isinstance(formal_op, str) and isinstance(formal_expr, str):
        if not _grounding_numbers_match(prompt, formal_expr):
            return VerificationResult(
                result.task_id,
                "rejected",
                "rejected",
                "formalized expression numbers are not grounded in prompt",
                {"formal_op": formal_op, "formal_expr": formal_expr},
            )
        try:
            expected = execute_formal_spec(formal_op, formal_expr).value
        except SymbolicError as exc:
            return VerificationResult(result.task_id, "rejected", "rejected", str(exc), {})
        passed = result.answer == expected or str(result.answer) == str(expected)
        return VerificationResult(
            result.task_id,
            "verified" if passed else "rejected",
            "exact_formalized" if passed else "rejected",
            f"grounded formalization ({formal_op}): {formal_expr}",
            {"formal_op": formal_op, "formal_expr": formal_expr, "candidate": result.answer},
        )

    return VerificationResult(
        result.task_id,
        "unverified_neural",
        "calibrated_model",
        "no deterministic oracle for open natural-language prompt",
        {"candidate": result.answer},
    )


def verify_expert_result(record: dict, result: ExpertResult) -> VerificationResult:
    if result.status != "ok" or result.answer is None:
        return VerificationResult(
            result.task_id, "not_applicable", "none", f"expert status: {result.status}", {}
        )
    return verify_candidate(result.task_id, record["category"], record["prompt"], result.answer)


def verified_consensus(results: list[tuple[ExpertResult, VerificationResult]]) -> dict:
    verified = [(result, check) for result, check in results if check.passed]
    answers = {str(result.answer) for result, _ in verified}
    if len(answers) == 1 and verified:
        strength = (
            "exact"
            if all(check.strength == "exact" for _, check in verified)
            else verified[0][1].strength
        )
        return {"status": "verified", "answer": verified[0][0].answer, "strength": strength}
    if len(answers) > 1:
        return {"status": "conflict", "answer": None, "strength": "rejected"}
    return {"status": "abstain", "answer": None, "strength": "none"}


def evidence_hierarchy_consensus(
    candidates: list[tuple[ExpertResult, VerificationResult, float]],
    *,
    confidence_threshold: float = 0.55,
    preserve_formalized_confidence: bool = False,
) -> dict[str, object]:
    """Resolve candidates using MASTER_RUNBOOK §6 evidence hierarchy."""
    exact_verified = [
        (res, chk, cal_conf)
        for res, chk, cal_conf in candidates
        if chk.passed and chk.strength in {"exact", "exact_rational", "exact_formalized"}
    ]
    if exact_verified:
        exact_answers = {str(res.answer) for res, _, _ in exact_verified}
        if len(exact_answers) == 1:
            best_res, best_chk, best_conf = max(exact_verified, key=lambda item: item[2])
            has_strict_exact = any(
                chk.strength in {"exact", "exact_rational"} for _, chk, _ in exact_verified
            )
            conf_out = (
                float(best_conf)
                if (
                    preserve_formalized_confidence
                    and not has_strict_exact
                    and best_chk.strength == "exact_formalized"
                )
                else 1.0
            )
            return {
                "status": "verified",
                "answer": best_res.answer,
                "strength": best_chk.strength,
                "confidence": conf_out,
                "supporting_experts": [res.expert_id for res, _, _ in exact_verified],
            }
        return {
            "status": "conflict",
            "answer": None,
            "strength": "rejected",
            "confidence": 0.0,
            "supporting_experts": [res.expert_id for res, _, _ in exact_verified],
        }

    # Tier 5/6: Calibrated specialist reliability (only for non-rejected neural/table outputs)
    model_candidates = [
        (res, chk, cal_conf)
        for res, chk, cal_conf in candidates
        if res.status == "ok" and res.answer is not None and chk.status != "rejected"
    ]
    if not model_candidates:
        return {
            "status": "abstain",
            "answer": None,
            "strength": "none",
            "confidence": 0.0,
            "supporting_experts": [],
        }

    grouped: dict[str, list[tuple[ExpertResult, float]]] = defaultdict(list)
    for res, _, cal_conf in model_candidates:
        grouped[str(res.answer)].append((res, float(cal_conf)))

    best_key, best_members = max(
        grouped.items(),
        key=lambda item: (
            max(conf for _, conf in item[1]),
            len(item[1]),
            sum(conf for _, conf in item[1]) / len(item[1]),
        ),
    )
    del best_key
    group_conf = max(conf for _, conf in best_members)
    if group_conf >= confidence_threshold:
        return {
            "status": "calibrated",
            "answer": best_members[0][0].answer,
            "strength": "calibrated_model",
            "confidence": group_conf,
            "supporting_experts": [res.expert_id for res, _ in best_members],
        }
    return {
        "status": "abstain",
        "answer": None,
        "strength": "none",
        "confidence": group_conf,
        "supporting_experts": [],
    }


def self_test() -> dict:
    cases = [
        verify_candidate("arithmetic", "arithmetic", "3 + 4 * 2", "11"),
        verify_candidate("linear", "linear_equations", "3*x + 4 = 19", "5"),
        verify_candidate("graph", "graph_paths", "path a to c via b", ["a", "c"]),
        verify_candidate("wrong", "arithmetic", "3 + 4 * 2", "12"),
    ]
    return {
        "ok": [case.passed for case in cases] == [True, True, False, False],
        "cases": [
            {"task_id": case.task_id, "status": case.status, "strength": case.strength}
            for case in cases
        ],
    }
