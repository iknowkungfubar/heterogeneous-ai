import sys

import pytest

from hai.common.schema import ExpertResult
from hai.verification.layer import (
    HAS_Z3,
    VerificationResult,
    evidence_hierarchy_consensus,
    verified_consensus,
    verify_candidate,
    verify_expert_result,
)


def test_verifier_accepts_independent_exact_and_substitution_checks() -> None:
    arithmetic = verify_candidate("a", "arithmetic", "3 + 4 * 2", "11")
    equation = verify_candidate("e", "linear_equations", "3*x + 4 = 19", "5")

    assert arithmetic.passed and arithmetic.strength == "exact"
    assert equation.passed and equation.strength == ("exact" if HAS_Z3 else "exact_rational")


def test_verifier_linear_substitution_rational_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "z3", None)
    passed = verify_candidate("e-ok", "linear_equations", "3*x + 4 = 19", "5")
    wrong = verify_candidate("e-bad", "linear_equations", "3*x + 4 = 19", "6")

    assert passed.passed
    assert passed.strength == "exact_rational"
    assert "exact rational substitution" in passed.reason
    assert wrong.status == "rejected"
    assert wrong.strength == "rejected"


@pytest.mark.skipif(not HAS_Z3, reason="z3-solver is not installed in this environment")
def test_verifier_linear_substitution_z3_solver() -> None:
    equation = verify_candidate("e-z3", "linear_equations", "3*x + 4 = 19", "5")
    wrong = verify_candidate("e-z3-bad", "linear_equations", "3*x + 4 = 19", "6")

    assert equation.passed
    assert equation.strength == "exact"
    assert "Z3 substitution:" in equation.reason
    assert wrong.status == "rejected"


def test_verifier_rejects_plausible_wrong_candidates() -> None:
    wrong_arithmetic = verify_candidate("a", "arithmetic", "3 + 4 * 2", "12")
    wrong_path = verify_candidate("g", "graph_paths", "path a to c via b", ["a", "c"])

    assert wrong_arithmetic.status == "rejected"
    assert wrong_path.status == "rejected"


def test_verified_consensus_requires_independent_verification() -> None:
    result = ExpertResult(
        schema_version="1.0", task_id="a", expert_id="symbolic", answer="11"
    )
    check = verify_expert_result(
        {"category": "arithmetic", "prompt": "3 + 4 * 2"}, result
    )

    assert verified_consensus([(result, check)]) == {
        "status": "verified",
        "answer": "11",
        "strength": "exact",
    }


def test_monotonic_consensus_does_not_dilute_high_confidence_agreement() -> None:
    r_high = ExpertResult(
        schema_version="1.0", task_id="s1", expert_id="wtable-lm", answer="library"
    )
    r_low = ExpertResult(
        schema_version="1.0", task_id="s1", expert_id="hybrid-8-1", answer="library"
    )
    unverified = VerificationResult(
        "s1", "unverified_neural", "calibrated_model", "open natural language", {}
    )
    decision = evidence_hierarchy_consensus(
        [(r_high, unverified, 0.73), (r_low, unverified, 0.24)],
        confidence_threshold=0.55,
    )
    assert decision["status"] == "calibrated"
    assert decision["answer"] == "library"
    assert decision["confidence"] == pytest.approx(0.73)
    assert decision["supporting_experts"] == ["wtable-lm", "hybrid-8-1"]


def test_monotonic_consensus_abstains_when_max_below_threshold() -> None:
    unverified = VerificationResult(
        "s2", "unverified_neural", "calibrated_model", "open natural language", {}
    )
    candidates = [
        (
            ExpertResult(schema_version="1.0", task_id="s2", expert_id=f"e{i}", answer="x"),
            unverified,
            0.25,
        )
        for i in range(3)
    ]
    decision = evidence_hierarchy_consensus(candidates, confidence_threshold=0.55)
    assert decision["status"] == "abstain"
    assert decision["answer"] is None
    assert decision["confidence"] == pytest.approx(0.25)
