from __future__ import annotations

import json
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import yaml

from hai.calibration.engine import (
    apply_calibrator_score,
    calibration_metrics,
    load_calibrator_artifact,
)
from hai.evaluation.benchmark import _manifest_path, _read_records, load_benchmark_config
from hai.experts.protocol import ExpertAdapter, core_experts
from hai.routing.router import load_router_artifact, route_prompt_with_artifact
from hai.verification.layer import (
    evidence_hierarchy_consensus,
    verified_consensus,
    verify_expert_result,
    verify_inference_result,
)


class AblationError(ValueError):
    """Raised when an ablation suite is not frozen or cannot be evaluated."""


def _percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower, upper = int(position), min(int(position) + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def _bootstrap_interval(
    values: list[int], seeds: list[int], iterations: int
) -> tuple[float, float]:
    if not values:
        return (0.0, 0.0)
    estimates = []
    for seed in seeds:
        rng = random.Random(seed)
        for _ in range(iterations):
            sample = [values[rng.randrange(len(values))] for _ in values]
            estimates.append(sum(sample) / len(sample))
    return _percentile(estimates, 0.025), _percentile(estimates, 0.975)


def compute_empirical_baselines(
    records: list[dict[str, Any]],
    train_records: list[dict[str, Any]],
    *,
    seed: int = 1337,
) -> dict[str, float]:
    """Compute majority-class and seeded random baselines empirically (never hardcoded)."""
    if not records:
        return {"majority_class_accuracy": 0.0, "random_guess_accuracy": 0.0}
    train_answers = [json.dumps(r["answer"], sort_keys=True) for r in train_records] or [
        json.dumps(r["answer"], sort_keys=True) for r in records
    ]
    modal_answer = Counter(train_answers).most_common(1)[0][0]
    unique_answers = sorted(set(train_answers))
    rng = random.Random(seed)

    maj_correct = sum(
        int(json.dumps(r["answer"], sort_keys=True) == modal_answer) for r in records
    )
    rand_correct = sum(
        int(json.dumps(r["answer"], sort_keys=True) == rng.choice(unique_answers))
        for r in records
    )
    return {
        "majority_class_accuracy": maj_correct / len(records),
        "random_guess_accuracy": rand_correct / len(records),
    }


def _evaluate_supported_variant_v1(records: list[dict], variant: str) -> dict:
    experts = core_experts()
    selected = experts["symbolic"]
    correct = []
    accepted = 0
    abstained = 0
    latencies = []
    traces = []
    for record in records:
        results = []
        adapters = [selected] if variant != "all-experts" else list(experts.values())
        for expert in adapters:
            result = expert.answer(record["id"], record["prompt"])
            verification = verify_expert_result(record, result)
            results.append((result, verification))
            if result.latency_ms is not None:
                latencies.append(result.latency_ms)
        decision = verified_consensus(results)
        if decision["status"] == "verified":
            accepted += 1
            is_correct = int(decision["answer"] == record["answer"])
            correct.append(is_correct)
        else:
            abstained += 1
            correct.append(0)
        traces.append(
            {
                "task_id": record["id"],
                "decision": decision["status"],
                "experts_called": len(adapters),
            }
        )
    total = len(records)
    return {
        "status": "scored",
        "samples": total,
        "correct": sum(correct),
        "task_accuracy": sum(correct) / total if total else 0.0,
        "coverage": accepted / total if total else 0.0,
        "selective_accuracy": sum(correct) / accepted if accepted else 0.0,
        "abstained": abstained,
        "experts_per_request": len(experts) if variant == "all-experts" else 1,
        "median_latency_ms": statistics.median(latencies) if latencies else None,
        "p95_latency_ms": _percentile(latencies, 0.95) if latencies else None,
        "correct_samples": correct,
        "decision_trace": traces[:5],
    }


def _evaluate_variant_v2(
    records: list[dict[str, Any]],
    variant: str,
    experts: dict[str, ExpertAdapter],
    *,
    router_artifact: dict[str, Any] | None = None,
    calibrator_artifact: dict[str, Any] | None = None,
    confidence_threshold: float = 0.55,
) -> dict[str, Any]:
    correct_flags: list[int] = []
    verified_correct = 0
    accepted = 0
    abstained = 0
    latencies: list[float] = []
    calls_per_req: list[int] = []
    active_params_per_req: list[int] = []
    cal_scores: list[float] = []
    cal_labels: list[int] = []
    cat_correct: dict[str, int] = defaultdict(int)
    cat_total: dict[str, int] = defaultdict(int)
    traces: list[dict[str, Any]] = []

    for record in records:
        cat = str(record.get("category", "unknown"))
        cat_total[cat] += 1
        if variant == "heterogeneous-core":
            if router_artifact is None:
                raise AblationError("heterogeneous-core requires a TRAIN-fitted router artifact")
            route = route_prompt_with_artifact(
                router_artifact,
                record["prompt"],
                confidence_threshold=confidence_threshold,
                available_experts=set(experts),
            )
            selected_ids = list(route["selected_experts"])
        elif variant == "all-experts":
            selected_ids = list(experts)
        elif variant == "symbolic-only":
            selected_ids = ["symbolic"] if "symbolic" in experts else []
        elif variant == "hybrid-8-1-wtable":
            # Legacy core-m2-v2 alias preserved for backward compatibility
            hyb = experts.get("hybrid-8-1")
            if hyb is not None and getattr(hyb, "model", None) is not None:
                selected_ids = ["hybrid-8-1"]
            elif "wtable-lm" in experts:
                selected_ids = ["wtable-lm"]
            else:
                selected_ids = []
        else:
            selected_ids = [variant] if variant in experts else []

        if not selected_ids:
            abstained += 1
            correct_flags.append(0)
            calls_per_req.append(0)
            active_params_per_req.append(0)
            traces.append({"task_id": record["id"], "decision": "abstain", "experts_called": []})
            continue

        candidates = []
        req_params = 0
        for eid in selected_ids:
            res = experts[eid].answer(record["id"], record["prompt"])
            chk = verify_inference_result(record["prompt"], res)
            raw_conf = float(res.raw_confidence or 0.0)
            cal_conf = (
                1.0
                if chk.passed
                else (
                    0.0
                    if chk.status == "rejected"
                    else (
                        apply_calibrator_score(calibrator_artifact, raw_conf, expert_id=eid)
                        if calibrator_artifact is not None
                        else raw_conf
                    )
                )
            )
            candidates.append((res, chk, cal_conf))
            if res.latency_ms is not None:
                latencies.append(res.latency_ms)
            req_params += int(res.metadata.get("active_parameters", 0))
            if res.status == "ok" and res.answer is not None:
                cal_scores.append(cal_conf)
                cal_labels.append(int(res.answer == record["answer"]))

        calls_per_req.append(len(selected_ids))
        active_params_per_req.append(req_params)

        decision = evidence_hierarchy_consensus(
            candidates, confidence_threshold=confidence_threshold
        )
        if decision["status"] in {"verified", "calibrated"}:
            accepted += 1
            is_ok = int(decision["answer"] == record["answer"])
            correct_flags.append(is_ok)
            cat_correct[cat] += is_ok
            if decision["status"] == "verified":
                verified_correct += is_ok
        else:
            abstained += 1
            correct_flags.append(0)

        traces.append(
            {
                "task_id": record["id"],
                "decision": decision["status"],
                "strength": decision["strength"],
                "experts_called": selected_ids,
            }
        )

    total = len(records)
    if not any(calls_per_req):
        return {
            "status": "not_applicable",
            "reason": f"variant {variant!r} has no loaded specialist in current runtime",
        }
    cal_report = (
        calibration_metrics(cal_scores, cal_labels)
        if cal_scores
        else {"ece": None, "brier": None}
    )
    return {
        "status": "scored",
        "samples": total,
        "correct": sum(correct_flags),
        "task_accuracy": sum(correct_flags) / total if total else 0.0,
        "verified_accuracy": verified_correct / total if total else 0.0,
        "coverage": accepted / total if total else 0.0,
        "abstention_rate": abstained / total if total else 0.0,
        "selective_accuracy": sum(correct_flags) / accepted if accepted else 0.0,
        "abstained": abstained,
        "experts_per_request": sum(calls_per_req) / total if total else 0.0,
        "mean_active_parameters": sum(active_params_per_req) / total if total else 0.0,
        "ece": cal_report["ece"],
        "brier": cal_report["brier"],
        "median_latency_ms": statistics.median(latencies) if latencies else None,
        "p95_latency_ms": _percentile(latencies, 0.95) if latencies else None,
        "category_accuracy": {
            c: cat_correct[c] / cat_total[c] for c in sorted(cat_total)
        },
        "correct_samples": correct_flags,
        "decision_trace": traces[:5],
    }


def run_ablation_v2(
    config_path: Path,
    root: Path,
    split: str = "validation",
    *,
    experts: dict[str, ExpertAdapter] | None = None,
    router_artifact: dict[str, Any] | None = None,
    calibrator_artifact: dict[str, Any] | None = None,
) -> dict[str, Any]:
    suite = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(suite, dict) or suite.get("id") not in {"core-m2-v2", "core-m2-v3"}:
        raise AblationError("ablation config must declare core-m2-v2 or core-m2-v3")
    if split not in {"validation", "test"}:
        raise AblationError("core-m2 ablation split must be validation or test")

    is_v3 = suite.get("id") == "core-m2-v3"
    default_bench = (
        "configs/benchmarks/core-v3.yaml" if is_v3 else "configs/benchmarks/core-v2.yaml"
    )
    bench_cfg_path = root / suite.get("benchmark_config", default_bench)
    benchmark_config = load_benchmark_config(bench_cfg_path)
    manifest = yaml.safe_load(_manifest_path(root, benchmark_config).read_text(encoding="utf-8"))
    records = _read_records(root, manifest, split)
    train_records = _read_records(root, manifest, "train")
    require_real = bool(suite.get("require_real_checkpoints", False))
    pool = (
        experts
        if experts is not None
        else core_experts(
            train_records=train_records,
            root=root,
            require_real_checkpoints=require_real,
        )
    )

    resolved_router = router_artifact
    if resolved_router is None:
        default_router_dir = (
            "artifacts/routers/router-v3" if is_v3 else "artifacts/routers/router-v2"
        )
        router_dir = root / suite.get("router_dir", default_router_dir)
        if (router_dir / "router.json").is_file():
            resolved_router = load_router_artifact(router_dir)

    resolved_calibrator = calibrator_artifact
    if resolved_calibrator is None:
        default_cal = (
            "artifacts/calibration/calibrator-v3.json"
            if is_v3
            else "artifacts/calibration/calibrator-v2.json"
        )
        cal_path = root / suite.get("calibrator_artifact", default_cal)
        if cal_path.is_file():
            resolved_calibrator = load_calibrator_artifact(cal_path)

    thresh = float(suite.get("frozen_validation_threshold", 0.55))
    results: dict[str, Any] = {}
    for variant in suite["variants"]:
        res = _evaluate_variant_v2(
            records,
            variant,
            pool,
            router_artifact=resolved_router,
            calibrator_artifact=resolved_calibrator,
            confidence_threshold=thresh,
        )
        if res.get("status") == "scored":
            res["bootstrap_task_accuracy_95ci"] = _bootstrap_interval(
                res.pop("correct_samples"),
                suite["bootstrap_seeds"],
                suite["bootstrap_iterations"],
            )
        results[variant] = res

    baselines = compute_empirical_baselines(
        records, train_records, seed=int(suite["bootstrap_seeds"][0])
    )
    return {
        "suite": suite["id"],
        "benchmark": suite["benchmark"],
        "split": split,
        "frozen_validation_threshold": thresh,
        "empirical_baselines": baselines,
        "bootstrap": {
            "seeds": suite["bootstrap_seeds"],
            "iterations": suite["bootstrap_iterations"],
            "interval": "percentile-95",
        },
        "results": results,
    }


def run_ablation(config_path: Path, root: Path, split: str = "test") -> dict:
    suite = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if isinstance(suite, dict) and suite.get("id") in {"core-m2-v2", "core-m2-v3"}:
        return run_ablation_v2(config_path, root, split)
    if not isinstance(suite, dict) or suite.get("id") != "core-m2":
        raise AblationError("ablation config must declare core-m2, core-m2-v2, or core-m2-v3")
    if split != "test":
        raise AblationError("core-m2 ablation is frozen for TEST evaluation only")
    benchmark_config = load_benchmark_config(root / "configs" / "benchmarks" / "core.yaml")
    manifest = yaml.safe_load(_manifest_path(root, benchmark_config).read_text(encoding="utf-8"))
    records = _read_records(root, manifest, split)
    results = {}
    for variant in suite["variants"]:
        if variant in {"transformer-baseline", "gru-sequence"}:
            results[variant] = {
                "status": "not_applicable",
                "reason": "no structured-output adapter in the frozen protocol",
            }
            continue
        result = _evaluate_supported_variant_v1(records, variant)
        result["bootstrap_task_accuracy_95ci"] = _bootstrap_interval(
            result.pop("correct_samples"), suite["bootstrap_seeds"], suite["bootstrap_iterations"]
        )
        results[variant] = result
    return {
        "suite": suite["id"],
        "benchmark": suite["benchmark"],
        "split": split,
        "frozen_validation_threshold": suite["frozen_validation_threshold"],
        "bootstrap": {
            "seeds": suite["bootstrap_seeds"],
            "iterations": suite["bootstrap_iterations"],
            "interval": "percentile-95",
        },
        "results": results,
        "conclusion": (
            "negative-core-value: learned structured baselines are not applicable "
            "and symbolic coverage is limited"
        ),
    }


def milestone_report(path: Path) -> dict:
    if not path.is_file():
        raise AblationError(f"ablation report does not exist: {path}")
    return json.loads(path.read_text(encoding="utf-8"))
