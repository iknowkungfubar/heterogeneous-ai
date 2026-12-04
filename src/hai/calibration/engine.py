from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import yaml

from hai.common.schema import ExpertResult
from hai.data.pipeline import sha256_file
from hai.evaluation.benchmark import _manifest_path, _read_records, load_benchmark_config
from hai.experts.protocol import ExpertAdapter, core_experts
from hai.verification.layer import VerificationResult, verified_consensus, verify_inference_result


class CalibrationError(ValueError):
    """Raised when calibration inputs, split isolation, or artifacts violate contracts."""


MIN_EXPERT_CALIBRATION_SAMPLES = 8


def _clip(value: float) -> float:
    return min(max(value, 1e-6), 1.0 - 1e-6)


def _logit(value: float) -> float:
    clipped = _clip(value)
    return math.log(clipped / (1.0 - clipped))


def _sigmoid(value: float) -> float:
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-min(value, 30.0)))
    exp_v = math.exp(max(value, -30.0))
    return exp_v / (1.0 + exp_v)


def split_validation_records(
    records: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministically partition VALIDATION into disjoint validation_cal and validation_eval."""
    if len(records) < 2:
        raise CalibrationError("need at least 2 validation records for disjoint cal/eval split")
    by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        by_category[str(rec.get("category", "default"))].append(rec)

    cal_records: list[dict[str, Any]] = []
    eval_records: list[dict[str, Any]] = []
    for cat in sorted(by_category):
        group = sorted(by_category[cat], key=lambda item: str(item["id"]))
        for idx, rec in enumerate(group):
            if idx % 2 == 0:
                cal_records.append(rec)
            else:
                eval_records.append(rec)
    if not cal_records or not eval_records:
        mid = len(records) // 2
        cal_records = list(records[:mid])
        eval_records = list(records[mid:])

    cal_ids = {rec["id"] for rec in cal_records}
    eval_ids = {rec["id"] for rec in eval_records}
    if not cal_ids.isdisjoint(eval_ids):
        raise CalibrationError("validation_cal and validation_eval must be strictly disjoint")
    return cal_records, eval_records


def fit_isotonic(scores: list[float], labels: list[int]) -> list[list[float]]:
    blocks: list[list[float]] = []
    for score, label in sorted(zip(scores, labels, strict=True)):
        blocks.append([float(score), float(score), 1.0, float(label)])
        while len(blocks) > 1 and (blocks[-2][3] / blocks[-2][2]) > (blocks[-1][3] / blocks[-1][2]):
            right = blocks.pop()
            left = blocks.pop()
            blocks.append([left[0], right[1], left[2] + right[2], left[3] + right[3]])
    return blocks


def apply_isotonic(scores: list[float], blocks: list[list[float]]) -> list[float]:
    if not blocks:
        return list(scores)
    out: list[float] = []
    for score in scores:
        if score <= blocks[0][0]:
            out.append(float(blocks[0][3] / blocks[0][2]))
        elif score >= blocks[-1][1]:
            out.append(float(blocks[-1][3] / blocks[-1][2]))
        else:
            chosen = min(
                blocks,
                key=lambda blk: 0.0
                if blk[0] <= score <= blk[1]
                else min(abs(score - blk[0]), abs(score - blk[1])),
            )
            out.append(float(chosen[3] / chosen[2]))
    return out


def fit_logistic(scores: list[float], labels: list[int]) -> tuple[float, float]:
    weight, bias = 1.0, 0.0
    n = max(1, len(scores))
    for _ in range(400):
        grad_w = 0.0
        grad_b = 0.0
        for score, label in zip(scores, labels, strict=True):
            err = _sigmoid(weight * score + bias) - label
            grad_w += err * score
            grad_b += err
        weight -= 0.25 * grad_w / n
        bias -= 0.25 * grad_b / n
    return float(weight), float(bias)


def apply_logistic(scores: list[float], weight: float, bias: float) -> list[float]:
    return [_sigmoid(weight * score + bias) for score in scores]


def fit_temperature(scores: list[float], labels: list[int]) -> float:
    candidates = [0.25 + index * 0.05 for index in range(76)]
    best = min(
        candidates,
        key=lambda temp: sum(
            (label - _sigmoid(_logit(score) / temp)) ** 2
            for score, label in zip(scores, labels, strict=True)
        ),
    )
    return float(best)


def apply_temperature(scores: list[float], temperature: float) -> list[float]:
    return [_sigmoid(_logit(score) / max(temperature, 1e-4)) for score in scores]


def calibration_metrics(scores: list[float], labels: list[int], bins: int = 10) -> dict[str, Any]:
    if not scores or len(scores) != len(labels):
        raise CalibrationError("scores and labels must be non-empty and equal length")
    brier = sum((score - label) ** 2 for score, label in zip(scores, labels, strict=True)) / len(
        scores
    )
    ece = 0.0
    reliability = []
    for index in range(bins):
        lower, upper = index / bins, (index + 1) / bins
        members = [
            (score, label)
            for score, label in zip(scores, labels, strict=True)
            if lower <= score < upper or (index == bins - 1 and score == upper)
        ]
        if members:
            mean_score = sum(score for score, _ in members) / len(members)
            accuracy = sum(label for _, label in members) / len(members)
            ece += len(members) / len(scores) * abs(mean_score - accuracy)
            reliability.append(
                {
                    "bin": index,
                    "count": len(members),
                    "confidence": mean_score,
                    "accuracy": accuracy,
                }
            )
    return {"ece": ece, "brier": brier, "reliability": reliability}


def _collect_expert_samples(
    records: list[dict[str, Any]], experts: dict[str, ExpertAdapter]
) -> list[tuple[dict[str, Any], ExpertResult, VerificationResult, int]]:
    outputs: list[tuple[dict[str, Any], ExpertResult, VerificationResult, int]] = []
    for record in records:
        for adapter in experts.values():
            result = adapter.answer(record["id"], record["prompt"])
            if result.status != "ok" or result.answer is None:
                continue
            verification = verify_inference_result(record["prompt"], result)
            label = int(result.answer == record["answer"])
            outputs.append((record, result, verification, label))
    if not outputs:
        # Fallback: include symbolic even if all abstained on a miniature fixture
        sym = experts["symbolic"]
        for record in records:
            result = sym.answer(record["id"], record["prompt"])
            verification = verify_inference_result(record["prompt"], result)
            label = int(result.status == "ok" and result.answer == record["answer"])
            outputs.append((record, result, verification, label))
    return outputs


def save_calibrator_artifact(artifact: dict[str, Any], path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(artifact, indent=2, sort_keys=True), encoding="utf-8")
    digest = sha256_file(path)
    path.with_suffix(".json.sha256").write_text(f"{digest}  {path.name}\n", encoding="utf-8")
    return digest


def load_calibrator_artifact(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise CalibrationError(f"calibrator artifact missing: {path}")
    sidecar = path.with_suffix(".json.sha256")
    if not sidecar.is_file():
        raise CalibrationError(f"calibrator SHA-256 sidecar missing: {sidecar}")
    tokens = sidecar.read_text(encoding="utf-8").strip().split()
    if not tokens:
        raise CalibrationError(f"calibrator SHA-256 sidecar is empty: {sidecar}")
    expected = tokens[0].lower()
    actual = sha256_file(path)
    if actual != expected:
        raise CalibrationError(
            f"calibrator SHA-256 mismatch: expected {expected}, got {actual}"
        )
    return json.loads(path.read_text(encoding="utf-8"))


def _apply_curve_params(method: str, params: dict[str, Any], raw_score: float) -> float:
    if method == "temperature":
        return apply_temperature([raw_score], float(params.get("temperature", 1.0)))[0]
    if method == "logistic":
        return apply_logistic(
            [raw_score], float(params.get("weight", 1.0)), float(params.get("bias", 0.0))
        )[0]
    if method == "isotonic":
        return apply_isotonic([raw_score], list(params.get("blocks", [])))[0]
    return float(raw_score)


def apply_calibrator_score(
    artifact: dict[str, Any],
    raw_score: float,
    *,
    expert_id: str | None = None,
) -> float:
    by_expert = artifact.get("calibrators_by_expert")
    if expert_id is not None and isinstance(by_expert, dict) and expert_id in by_expert:
        expert_entry = by_expert[expert_id]
        if isinstance(expert_entry, dict):
            method = expert_entry.get("selected_method", "temperature")
            params = expert_entry.get("fitted_params", {})
            return _apply_curve_params(method, params, raw_score)
    if "blocks" in artifact and "fitted_params" not in artifact:
        return apply_isotonic([raw_score], list(artifact.get("blocks", [])))[0]
    method = artifact.get("selected_method", "temperature")
    params = artifact.get("fitted_params", {})
    return _apply_curve_params(method, params, raw_score)


def _fit_and_eval_methods(
    cal_scores: list[float],
    cal_labels: list[int],
    eval_scores: list[float],
    eval_labels: list[int],
    methods: tuple[str, ...],
) -> tuple[str, dict[str, Any], dict[str, dict[str, Any]]]:
    fitted_params: dict[str, Any] = {}
    eval_method_metrics: dict[str, dict[str, Any]] = {}
    target_scores = eval_scores if eval_scores else cal_scores
    target_labels = eval_labels if eval_scores else cal_labels
    for selected in methods:
        if selected == "temperature":
            temp = fit_temperature(cal_scores, cal_labels)
            fitted_params["temperature"] = {"temperature": temp}
            calibrated = apply_temperature(target_scores, temp)
        elif selected == "logistic":
            w, b = fit_logistic(cal_scores, cal_labels)
            fitted_params["logistic"] = {"weight": w, "bias": b}
            calibrated = apply_logistic(target_scores, w, b)
        elif selected == "isotonic":
            blocks = fit_isotonic(cal_scores, cal_labels)
            fitted_params["isotonic"] = {"blocks": blocks}
            calibrated = apply_isotonic(target_scores, blocks)
        else:
            raise CalibrationError(f"unsupported calibration method: {selected}")
        eval_method_metrics[selected] = calibration_metrics(calibrated, target_labels)
    if eval_scores:
        best_method = min(
            eval_method_metrics,
            key=lambda m: (eval_method_metrics[m]["brier"], eval_method_metrics[m]["ece"]),
        )
    else:
        best_method = "isotonic" if "isotonic" in fitted_params else methods[0]
    return best_method, fitted_params, eval_method_metrics


def calibrate(
    config_path: Path,
    root: Path,
    split: str = "validation",
    method: str = "all",
    *,
    experts: dict[str, ExpertAdapter] | None = None,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Fit calibrators on validation_cal and evaluate strictly on disjoint validation_eval."""
    if split != "validation":
        raise CalibrationError("calibration is restricted to the VALIDATION split")
    config = load_benchmark_config(config_path)
    manifest = yaml.safe_load(_manifest_path(root, config).read_text(encoding="utf-8"))
    val_records = _read_records(root, manifest, split)
    train_records = _read_records(root, manifest, "train")
    pool = (
        experts
        if experts is not None
        else core_experts(train_records=train_records, root=root)
    )

    val_cal_records, val_eval_records = split_validation_records(val_records)
    cal_outputs = _collect_expert_samples(val_cal_records, pool)
    eval_outputs = _collect_expert_samples(val_eval_records, pool)

    cal_scores = [float(res.raw_confidence or 0.0) for _, res, _, _ in cal_outputs]
    cal_labels = [lbl for _, _, _, lbl in cal_outputs]
    eval_scores = [float(res.raw_confidence or 0.0) for _, res, _, _ in eval_outputs]
    eval_labels = [lbl for _, _, _, lbl in eval_outputs]

    methods = ("temperature", "logistic", "isotonic") if method == "all" else (method,)
    best_method, fitted_params, eval_method_metrics = _fit_and_eval_methods(
        cal_scores, cal_labels, eval_scores, eval_labels, methods
    )

    by_expert_cal: dict[str, list[tuple[float, int]]] = defaultdict(list)
    for _, res, _, lbl in cal_outputs:
        by_expert_cal[res.expert_id].append((float(res.raw_confidence or 0.0), lbl))
    by_expert_eval: dict[str, list[tuple[float, int]]] = defaultdict(list)
    for _, res, _, lbl in eval_outputs:
        by_expert_eval[res.expert_id].append((float(res.raw_confidence or 0.0), lbl))

    calibrators_by_expert: dict[str, dict[str, Any]] = {}
    for eid in sorted(by_expert_cal):
        exp_cal_pairs = by_expert_cal[eid]
        if len(exp_cal_pairs) < MIN_EXPERT_CALIBRATION_SAMPLES:
            continue
        exp_cal_scores = [s for s, _ in exp_cal_pairs]
        exp_cal_labels = [lbl for _, lbl in exp_cal_pairs]
        exp_eval_pairs = by_expert_eval.get(eid, [])
        exp_eval_scores = [s for s, _ in exp_eval_pairs]
        exp_eval_labels = [lbl for _, lbl in exp_eval_pairs]
        exp_best, exp_params, exp_metrics = _fit_and_eval_methods(
            exp_cal_scores, exp_cal_labels, exp_eval_scores, exp_eval_labels, methods
        )
        raw_ref_scores = exp_eval_scores if exp_eval_scores else exp_cal_scores
        raw_ref_labels = exp_eval_labels if exp_eval_scores else exp_cal_labels
        exp_raw = calibration_metrics(raw_ref_scores, raw_ref_labels)
        calibrators_by_expert[eid] = {
            "selected_method": exp_best,
            "fitted_params": exp_params[exp_best],
            "all_fitted_params": exp_params,
            "validation_cal_samples": len(exp_cal_scores),
            "validation_eval_samples": len(exp_eval_scores),
            "positive_labels": sum(raw_ref_labels),
            "calibration_ece": exp_metrics[exp_best]["ece"],
            "calibration_brier": exp_metrics[exp_best]["brier"],
            "raw_ece": exp_raw["ece"],
            "raw_brier": exp_raw["brier"],
        }

    version = int(manifest.get("version", 1))
    default_name = "calibrator-v3.json" if version >= 3 else "calibrator-v2.json"
    artifact_path = output_path or (root / "artifacts" / "calibration" / default_name)
    artifact: dict[str, Any] = {
        "schema_version": "3.0" if version >= 3 else "2.0",
        "benchmark_id": manifest["benchmark_id"],
        "disjoint_splits": True,
        "validation_cal_ids": [r["id"] for r in val_cal_records],
        "validation_eval_ids": [r["id"] for r in val_eval_records],
        "selected_method": best_method,
        "fitted_params": fitted_params[best_method],
        "all_fitted_params": fitted_params,
        "held_out_metrics": eval_method_metrics[best_method],
        "calibrators_by_expert": calibrators_by_expert,
    }
    per_expert_cal_scores = [
        apply_calibrator_score(artifact, float(res.raw_confidence or 0.0), expert_id=res.expert_id)
        for _, res, _, _ in eval_outputs
    ]
    per_expert_held_out = calibration_metrics(per_expert_cal_scores, eval_labels)
    artifact["per_expert_held_out_metrics"] = per_expert_held_out
    artifact_sha = save_calibrator_artifact(artifact, artifact_path)

    return {
        "split": split,
        "disjoint_splits": True,
        "validation_cal_samples": len(cal_outputs),
        "validation_eval_samples": len(eval_outputs),
        "samples": len(eval_outputs),
        "positive_labels": sum(eval_labels),
        "raw": calibration_metrics(eval_scores, eval_labels),
        "methods": eval_method_metrics,
        "selected_method": best_method,
        "per_expert_held_out_metrics": per_expert_held_out,
        "calibrators_by_expert": {
            eid: {
                "selected_method": info["selected_method"],
                "validation_cal_samples": info["validation_cal_samples"],
                "validation_eval_samples": info["validation_eval_samples"],
                "calibration_ece": info["calibration_ece"],
                "calibration_brier": info["calibration_brier"],
            }
            for eid, info in calibrators_by_expert.items()
        },
        "calibrator_artifact": str(artifact_path),
        "calibrator_sha256": artifact_sha,
    }


def evaluate_consensus(
    config_path: Path,
    root: Path,
    split: str = "validation",
    *,
    experts: dict[str, ExpertAdapter] | None = None,
) -> dict[str, Any]:
    if split != "validation":
        raise CalibrationError("consensus validation evaluation requires split='validation'")
    config = load_benchmark_config(config_path)
    manifest = yaml.safe_load(_manifest_path(root, config).read_text(encoding="utf-8"))
    records = _read_records(root, manifest, split)
    train_records = _read_records(root, manifest, "train")
    pool = (
        experts
        if experts is not None
        else core_experts(train_records=train_records, root=root)
    )

    accepted = abstained = incorrect = 0
    traces = []
    per_record_pairs: list[
        tuple[dict[str, Any], list[tuple[ExpertResult, VerificationResult]]]
    ] = []
    for record in records:
        pairs = []
        for adapter in pool.values():
            res = adapter.answer(record["id"], record["prompt"])
            chk = verify_inference_result(record["prompt"], res)
            pairs.append((res, chk))
        per_record_pairs.append((record, pairs))
        decision = verified_consensus(pairs)
        if decision["status"] == "verified":
            accepted += 1
            incorrect += int(decision["answer"] != record["answer"])
        else:
            abstained += 1
        traces.append(
            {
                "task_id": record["id"],
                "decision": decision["status"],
                "strength": decision["strength"],
            }
        )

    accuracy_vs_coverage = []
    for threshold in (0.5, 0.75, 0.9):
        thresh_accepted = 0
        thresh_correct = 0
        for record, pairs in per_record_pairs:
            filtered = [
                (res, chk)
                for res, chk in pairs
                if chk.passed and float(res.raw_confidence or 0.0) >= threshold
            ]
            dec = verified_consensus(filtered)
            if dec["status"] == "verified":
                thresh_accepted += 1
                thresh_correct += int(dec["answer"] == record["answer"])
        accuracy_vs_coverage.append(
            {
                "threshold": threshold,
                "coverage": thresh_accepted / len(records) if records else 0.0,
                "selective_accuracy": (
                    thresh_correct / thresh_accepted if thresh_accepted else 0.0
                ),
            }
        )
    return {
        "split": split,
        "samples": len(records),
        "accepted": accepted,
        "abstained": abstained,
        "coverage": accepted / len(records) if records else 0.0,
        "selective_accuracy": (accepted - incorrect) / accepted if accepted else 0.0,
        "incorrect_accepted": incorrect,
        "accuracy_vs_coverage": accuracy_vs_coverage,
        "decision_trace": traces[:5],
    }


def write_report(report: dict, path: Path) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    return {"path": str(path), **report}
