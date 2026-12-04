from pathlib import Path

import pytest

from hai.calibration.engine import (
    CalibrationError,
    apply_calibrator_score,
    calibrate,
    calibration_metrics,
    load_calibrator_artifact,
    split_validation_records,
)
from hai.evaluation.benchmark import generate_benchmark


def test_calibration_metrics_report_perfect_reliability() -> None:
    result = calibration_metrics([0.0, 1.0], [0, 1])

    assert result["ece"] == 0.0
    assert result["brier"] == 0.0


def test_calibration_uses_validation_only_with_disjoint_cal_eval(tmp_path: Path) -> None:
    config = tmp_path / "benchmark.yaml"
    config.write_text(
        """id: fixture
version: 2
split_seed: 1337
samples_per_category: 6
categories:
  arithmetic: true
  linear_equations: true
  language_classification: true
""",
        encoding="utf-8",
    )
    generate_benchmark(config, tmp_path)

    result = calibrate(config, tmp_path)

    assert result["split"] == "validation"
    assert result["disjoint_splits"] is True
    assert result["validation_cal_samples"] > 0
    assert result["validation_eval_samples"] > 0
    assert set(result["methods"]) == {"temperature", "logistic", "isotonic"}

    artifact = load_calibrator_artifact(Path(result["calibrator_artifact"]))
    assert set(artifact["validation_cal_ids"]).isdisjoint(set(artifact["validation_eval_ids"]))
    score = apply_calibrator_score(artifact, 0.8)
    assert 0.0 <= score <= 1.0

    with pytest.raises(CalibrationError, match="VALIDATION"):
        calibrate(config, tmp_path, "test")


def test_split_validation_records_is_strictly_disjoint() -> None:
    records = [
        {"id": f"r-{i}", "category": "a" if i % 2 == 0 else "b"} for i in range(10)
    ]
    cal, ev = split_validation_records(records)
    assert len(cal) + len(ev) == 10
    assert {r["id"] for r in cal}.isdisjoint({r["id"] for r in ev})


def test_per_specialist_calibration_isolates_accurate_from_noisy_experts(tmp_path: Path) -> None:
    from hai.common.schema import EvidenceRef, ExpertResult
    from hai.experts.protocol import SymbolicExpert

    config = tmp_path / "benchmark-v3.yaml"
    config.write_text(
        """id: fixture-v3
version: 3
split_seed: 2027
samples_per_category: 24
categories:
  arithmetic: true
  language_classification: true
""",
        encoding="utf-8",
    )
    generate_benchmark(config, tmp_path)

    class _NoisyMathExpert:
        expert_id = "math-noise"
        model_version = "noise-1"

        def answer(self, task_id: str, prompt: str) -> ExpertResult:
            if any(ch.isdigit() for ch in prompt):
                return ExpertResult(
                    schema_version="1.0",
                    task_id=task_id,
                    expert_id=self.expert_id,
                    model_version=self.model_version,
                    answer="999999",
                    raw_score=0.9,
                    raw_confidence=0.9,
                    evidence=[EvidenceRef("stub", task_id, {})],
                )
            return ExpertResult(
                schema_version="1.0",
                task_id=task_id,
                expert_id=self.expert_id,
                model_version=self.model_version,
                answer=None,
                evidence=[EvidenceRef("na", task_id, {})],
                status="not_applicable",
            )

    class _AccurateLangExpert:
        expert_id = "lang-expert"
        model_version = "lang-1"

        def answer(self, task_id: str, prompt: str) -> ExpertResult:
            if any(ch.isdigit() for ch in prompt):
                return ExpertResult(
                    schema_version="1.0",
                    task_id=task_id,
                    expert_id=self.expert_id,
                    model_version=self.model_version,
                    answer=None,
                    evidence=[EvidenceRef("na", task_id, {})],
                    status="not_applicable",
                )
            pos_words = ("generous", "patient", "cheerful", "honest", "helpful", "kindly", "warmth")
            ans = "positive" if any(w in prompt.lower() for w in pos_words) else "negative"
            return ExpertResult(
                schema_version="1.0",
                task_id=task_id,
                expert_id=self.expert_id,
                model_version=self.model_version,
                answer=ans,
                raw_score=0.75,
                raw_confidence=0.75,
                evidence=[EvidenceRef("stub", task_id, {})],
            )

    pool = {
        "symbolic": SymbolicExpert(),
        "math-noise": _NoisyMathExpert(),
        "lang-expert": _AccurateLangExpert(),
    }
    report = calibrate(config, tmp_path, split="validation", experts=pool)
    artifact = load_calibrator_artifact(Path(report["calibrator_artifact"]))

    assert "math-noise" in artifact["calibrators_by_expert"]
    assert "lang-expert" in artifact["calibrators_by_expert"]
    lang_cal = apply_calibrator_score(artifact, 0.75, expert_id="lang-expert")
    math_cal = apply_calibrator_score(artifact, 0.90, expert_id="math-noise")
    unseen_cal = apply_calibrator_score(artifact, 0.75, expert_id="unseen-expert")

    assert lang_cal >= 0.55
    assert math_cal < 0.25
    assert 0.0 <= unseen_cal <= 1.0


def test_load_calibrator_requires_sha256_sidecar(tmp_path: Path) -> None:
    cal_path = tmp_path / "calibrator-v3.json"
    cal_path.write_text("{}", encoding="utf-8")
    with pytest.raises(CalibrationError, match="sidecar missing"):
        load_calibrator_artifact(cal_path)
