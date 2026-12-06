from __future__ import annotations

import json
import random
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

import yaml

from hai.calibration.engine import (
    _fit_and_eval_methods,
    apply_calibrator_score,
    calibration_metrics,
    load_calibrator_artifact,
    save_calibrator_artifact,
)
from hai.data.pipeline import sha256_file
from hai.evaluation.ablation import _bootstrap_interval, _percentile, compute_empirical_baselines
from hai.evaluation.benchmark import _read_records
from hai.evaluation.multimodal_benchmark import (
    load_multimodal_benchmark_config,
    read_multimodal_split,
)
from hai.experts.protocol import ExpertAdapter, all_experts
from hai.routing.router import (
    _DEFAULT_EXPERT_COSTS,
    load_router_artifact,
    route_prompt_with_artifact,
)
from hai.verification.layer import evidence_hierarchy_consensus, verify_inference_result

_CORE_EXPERT_ORDER: tuple[str, ...] = (
    "symbolic",
    "wtable-lm",
    "neuro-symbolic",
    "transformer-mla",
    "mamba2-ssd",
    "hybrid-8-1",
)


class MultimodalSystemError(ValueError):
    """Raised when multimodal orchestration suite inputs or artifacts violate contracts."""


def modality_rule_select(prompt: str, available_experts: set[str]) -> list[str]:
    """Deterministic structural-key dispatcher without learned signal/cost routing."""
    stripped = prompt.strip()
    if stripped.startswith("{"):
        try:
            payload = json.loads(stripped)
        except json.JSONDecodeError:
            candidates: list[str] = []
            if '"features"' in stripped or '"adjacency"' in stripped:
                candidates.append("gnn-v2")
            elif '"image"' in stripped and '"question"' in stripped:
                candidates.append("visual-fusion-v2")
            elif '"image"' in stripped:
                candidates.append("vision-v2")
            elif '"waveform"' in stripped:
                candidates.extend(["audio-v2", "speech-asr-v2"])
            return [eid for eid in candidates if eid in available_experts]
        if not isinstance(payload, dict):
            return []
        if "features" in payload or "adjacency" in payload:
            return ["gnn-v2"] if "gnn-v2" in available_experts else []
        if "image" in payload and "question" in payload:
            return ["visual-fusion-v2"] if "visual-fusion-v2" in available_experts else []
        if "image" in payload:
            return ["vision-v2"] if "vision-v2" in available_experts else []
        if "waveform" in payload:
            return [eid for eid in ("audio-v2", "speech-asr-v2") if eid in available_experts]
        return []
    return [eid for eid in _CORE_EXPERT_ORDER if eid in available_experts]


def fit_multimodal_calibrator(
    val_cal_records: list[dict[str, Any]],
    experts: dict[str, ExpertAdapter],
    core_calibrator: dict[str, Any] | None,
    output_path: Path,
) -> tuple[dict[str, Any], str]:
    """Fit held-out calibrators strictly on validation_cal for experts lacking one."""
    core_by_expert = (
        core_calibrator.get("calibrators_by_expert", {})
        if isinstance(core_calibrator, dict)
        else {}
    )
    samples_by_expert: dict[str, list[tuple[float, int]]] = defaultdict(list)
    has_native_calibrator: set[str] = set()

    for rec in val_cal_records:
        for eid, adapter in experts.items():
            if eid in core_by_expert or eid in has_native_calibrator:
                continue
            res = adapter.answer(rec["id"], rec["prompt"])
            if res.calibrated_confidence is not None:
                has_native_calibrator.add(eid)
                continue
            if res.status == "ok" and res.answer is not None:
                samples_by_expert[eid].append(
                    (float(res.raw_confidence or 0.0), int(res.answer == rec["answer"]))
                )

    calibrators_by_expert: dict[str, dict[str, Any]] = {}
    for eid in sorted(samples_by_expert):
        if eid in has_native_calibrator:
            continue
        pairs = samples_by_expert[eid]
        if len(pairs) < 2:
            continue
        if len(pairs) >= 6:
            cal_pairs = pairs[0::2]
            eval_pairs = pairs[1::2]
        else:
            cal_pairs = pairs
            eval_pairs = []
        cal_s = [s for s, _ in cal_pairs]
        cal_l = [lbl for _, lbl in cal_pairs]
        eval_s = [s for s, _ in eval_pairs]
        eval_l = [lbl for _, lbl in eval_pairs]
        best_m, params, metrics = _fit_and_eval_methods(
            cal_s, cal_l, eval_s, eval_l, ("temperature", "logistic", "isotonic")
        )
        calibrators_by_expert[eid] = {
            "selected_method": best_m,
            "fitted_params": params[best_m],
            "all_fitted_params": params,
            "validation_cal_samples": len(pairs),
            "positive_labels": sum(cal_l) + sum(eval_l),
            "calibration_ece": metrics[best_m]["ece"],
            "calibration_brier": metrics[best_m]["brier"],
        }

    artifact: dict[str, Any] = {
        "schema_version": "4.0",
        "benchmark_id": "multimodal-routing-v1",
        "validation_cal_ids": [str(r["id"]) for r in val_cal_records],
        "calibrators_by_expert": calibrators_by_expert,
    }
    digest = save_calibrator_artifact(artifact, output_path)
    return artifact, digest


def _resolve_calibrated_confidence(
    eid: str,
    res: Any,
    chk: Any,
    core_calibrator: dict[str, Any] | None,
    multimodal_calibrator: dict[str, Any] | None,
) -> float:
    """Enforce EVALUATION.md §1: 1.0 strictly for exact/exact_rational; calibrated otherwise."""
    if chk.passed and chk.strength in {"exact", "exact_rational"}:
        return 1.0
    if chk.status == "rejected":
        return 0.0
    if getattr(res, "calibrated_confidence", None) is not None:
        return float(res.calibrated_confidence)
    raw_conf = float(res.raw_confidence or 0.0)
    if (
        isinstance(core_calibrator, dict)
        and eid in core_calibrator.get("calibrators_by_expert", {})
    ):
        return float(apply_calibrator_score(core_calibrator, raw_conf, expert_id=eid))
    if (
        isinstance(multimodal_calibrator, dict)
        and eid in multimodal_calibrator.get("calibrators_by_expert", {})
    ):
        return float(apply_calibrator_score(multimodal_calibrator, raw_conf, expert_id=eid))
    return raw_conf


def _evaluate_multimodal_variant(
    records: list[dict[str, Any]],
    variant: str,
    experts: dict[str, ExpertAdapter],
    *,
    router_artifact: dict[str, Any] | None,
    core_calibrator: dict[str, Any] | None,
    multimodal_calibrator: dict[str, Any] | None,
    router_confidence_threshold: float,
    consensus_confidence_threshold: float,
    cost_weight: float,
    expensive_cost_threshold: float,
    expert_costs: dict[str, float],
) -> dict[str, Any]:
    available = set(experts)
    valid_correct: list[int] = []
    valid_accepted = 0
    valid_abstained = 0
    valid_verified_correct = 0
    valid_calls: list[int] = []
    valid_costs: list[float] = []
    valid_params: list[int] = []
    irrelevant_expensive_reqs = 0
    latencies: list[float] = []
    cal_scores: list[float] = []
    cal_labels: list[int] = []
    decision_scores: list[float] = []
    decision_labels: list[int] = []

    fam_correct: dict[str, int] = defaultdict(int)
    fam_total: dict[str, int] = defaultdict(int)
    fam_calls: dict[str, list[int]] = defaultdict(list)

    corrupt_total = 0
    corrupt_isolated = 0
    traces: list[dict[str, Any]] = []

    for rec in records:
        is_corrupt = bool(rec.get("corrupt", False))
        fam = str(rec.get("task_family", "unknown"))

        if variant == "multimodal-router":
            if router_artifact is None:
                raise MultimodalSystemError("multimodal-router requires TRAIN-fitted router-v4")
            route = route_prompt_with_artifact(
                router_artifact,
                rec["prompt"],
                confidence_threshold=router_confidence_threshold,
                cost_weight=cost_weight,
                available_experts=available,
            )
            selected_ids = list(route["selected_experts"])
        elif variant == "modality-rule":
            selected_ids = modality_rule_select(rec["prompt"], available)
        elif variant == "all-experts":
            selected_ids = list(experts)
        else:
            raise MultimodalSystemError(f"unsupported multimodal variant: {variant!r}")

        req_cost = sum(float(expert_costs.get(eid, 0.5)) for eid in selected_ids)
        if not selected_ids:
            if is_corrupt:
                corrupt_total += 1
                corrupt_isolated += 1
            else:
                fam_total[fam] += 1
                fam_calls[fam].append(0)
                valid_abstained += 1
                valid_correct.append(0)
                valid_calls.append(0)
                valid_costs.append(0.0)
                valid_params.append(0)
            if len(traces) < 10:
                traces.append(
                    {
                        "task_id": rec["id"],
                        "task_family": fam,
                        "corrupt": is_corrupt,
                        "decision": "abstain",
                        "experts_called": [],
                    }
                )
            continue

        candidates: list[tuple[Any, Any, float]] = []
        req_params = 0
        had_error = False
        for eid in selected_ids:
            try:
                res = experts[eid].answer(rec["id"], rec["prompt"])
            except Exception:
                had_error = True
                continue
            if res.status == "error":
                had_error = True
            if res.latency_ms is not None:
                latencies.append(float(res.latency_ms))
            req_params += int(res.metadata.get("active_parameters", 0))
            chk = verify_inference_result(rec["prompt"], res)
            cal_conf = _resolve_calibrated_confidence(
                eid, res, chk, core_calibrator, multimodal_calibrator
            )
            candidates.append((res, chk, cal_conf))
            if not is_corrupt and res.status == "ok" and res.answer is not None:
                cal_scores.append(cal_conf)
                cal_labels.append(int(res.answer == rec["answer"]))

        decision = evidence_hierarchy_consensus(
            candidates,
            confidence_threshold=consensus_confidence_threshold,
            preserve_formalized_confidence=True,
        )
        final_status = str(decision["status"])
        if final_status in {"abstain", "conflict"} and had_error:
            final_status = "error"

        if is_corrupt:
            corrupt_total += 1
            if final_status in {"error", "abstain"}:
                corrupt_isolated += 1
        else:
            fam_total[fam] += 1
            fam_calls[fam].append(len(selected_ids))
            valid_calls.append(len(selected_ids))
            valid_costs.append(req_cost)
            valid_params.append(req_params)
            relevant = set(rec.get("relevant_experts", []))
            if any(
                float(expert_costs.get(eid, 0.5)) >= expensive_cost_threshold
                and eid not in relevant
                for eid in selected_ids
            ):
                irrelevant_expensive_reqs += 1
            if final_status in {"verified", "calibrated"}:
                valid_accepted += 1
                is_ok = int(decision["answer"] == rec["answer"])
                valid_correct.append(is_ok)
                fam_correct[fam] += is_ok
                if final_status == "verified":
                    valid_verified_correct += is_ok
                decision_scores.append(float(decision["confidence"]))
                decision_labels.append(is_ok)
            else:
                valid_abstained += 1
                valid_correct.append(0)

        if len(traces) < 10:
            traces.append(
                {
                    "task_id": rec["id"],
                    "task_family": fam,
                    "corrupt": is_corrupt,
                    "decision": final_status,
                    "strength": decision["strength"],
                    "experts_called": selected_ids,
                }
            )

    n_valid = len(valid_correct)
    task_acc = sum(valid_correct) / n_valid if n_valid else 0.0
    mean_cost = sum(valid_costs) / n_valid if n_valid else 0.0
    cal_report = (
        calibration_metrics(cal_scores, cal_labels) if cal_scores else {"ece": None, "brier": None}
    )
    dec_cal_report = (
        calibration_metrics(decision_scores, decision_labels)
        if decision_scores
        else {"ece": None, "brier": None}
    )

    return {
        "status": "scored",
        "valid_samples": n_valid,
        "corrupt_samples": corrupt_total,
        "correct": sum(valid_correct),
        "task_accuracy": task_acc,
        "verified_accuracy": valid_verified_correct / n_valid if n_valid else 0.0,
        "coverage": valid_accepted / n_valid if n_valid else 0.0,
        "abstention_rate": valid_abstained / n_valid if n_valid else 0.0,
        "selective_accuracy": sum(valid_correct) / valid_accepted if valid_accepted else 0.0,
        "mean_cost": mean_cost,
        "cost_adjusted_utility": task_acc - cost_weight * mean_cost,
        "calls_per_request": sum(valid_calls) / n_valid if n_valid else 0.0,
        "mean_active_parameters": sum(valid_params) / n_valid if n_valid else 0.0,
        "irrelevant_expensive_call_rate": (
            irrelevant_expensive_reqs / n_valid if n_valid else 0.0
        ),
        "corrupt_isolated": corrupt_isolated,
        "corrupt_fault_isolation_rate": (
            corrupt_isolated / corrupt_total if corrupt_total else 1.0
        ),
        "ece": cal_report["ece"],
        "brier": cal_report["brier"],
        "decision_ece": dec_cal_report["ece"],
        "decision_brier": dec_cal_report["brier"],
        "median_latency_ms": statistics.median(latencies) if latencies else None,
        "p95_latency_ms": _percentile(latencies, 0.95) if latencies else None,
        "family_accuracy": {f: fam_correct[f] / fam_total[f] for f in sorted(fam_total)},
        "family_calls_per_request": {
            f: sum(fam_calls[f]) / len(fam_calls[f]) for f in sorted(fam_calls)
        },
        "correct_samples": valid_correct,
        "decision_trace": traces,
    }


def _peak_cuda_memory_bytes() -> int:
    try:
        import torch
    except ImportError:
        return 0
    if torch.cuda.is_available():
        return int(torch.cuda.max_memory_allocated())
    return 0


def _paired_bootstrap_interval(
    a_values: list[int],
    b_values: list[int],
    seeds: list[int],
    iterations: int,
) -> tuple[float, float]:
    """Compute percentile-95% paired bootstrap CI for mean(a - b) across identical records."""
    if not a_values or len(a_values) != len(b_values):
        return (0.0, 0.0)
    deltas = [a - b for a, b in zip(a_values, b_values, strict=True)]
    estimates: list[float] = []
    n = len(deltas)
    for seed in seeds:
        rng = random.Random(seed)
        for _ in range(iterations):
            sample = [deltas[rng.randrange(n)] for _ in range(n)]
            estimates.append(sum(sample) / n)
    return _percentile(estimates, 0.025), _percentile(estimates, 0.975)


def evaluate_multimodal_system(
    config_path: Path,
    root: Path,
    *,
    suite: str = "multimodal-routing-validation",
    experts: dict[str, ExpertAdapter] | None = None,
    router_artifact: dict[str, Any] | None = None,
    core_calibrator: dict[str, Any] | None = None,
    multimodal_calibrator: dict[str, Any] | None = None,
    require_real_checkpoints: bool | None = None,
) -> dict[str, Any]:
    """Evaluate unified P25 multimodal routing & orchestration on validation_eval or frozen TEST."""
    if suite not in {"multimodal-routing-validation", "multimodal-routing-test"}:
        raise MultimodalSystemError(f"unsupported system evaluation suite: {suite!r}")

    suite_cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(suite_cfg, dict) or suite_cfg.get("id") != "multimodal-routing-v1":
        raise MultimodalSystemError("ablation config must declare id: multimodal-routing-v1")

    bench_cfg_path = root / suite_cfg["benchmark_config"]
    bench_cfg = load_multimodal_benchmark_config(bench_cfg_path)
    manifest_path = root / bench_cfg["output_dir"] / "manifest.json"
    if not manifest_path.is_file():
        raise MultimodalSystemError(f"multimodal benchmark manifest missing: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    is_test = suite == "multimodal-routing-test"
    target_split = "test" if is_test else "validation_eval"
    eval_records = read_multimodal_split(root, manifest, target_split)
    train_records = read_multimodal_split(root, manifest, "train")
    val_cal_records = read_multimodal_split(root, manifest, "validation_cal")

    enforce_real = (
        bool(require_real_checkpoints)
        if require_real_checkpoints is not None
        else (bool(suite_cfg.get("require_real_checkpoints_on_test", True)) if is_test else False)
    )

    if experts is not None:
        pool = experts
    else:
        core_manifest_path = root / bench_cfg["core_manifest"]
        if core_manifest_path.is_file():
            core_manifest = yaml.safe_load(core_manifest_path.read_text(encoding="utf-8"))
            core_train = _read_records(root, core_manifest, "train")
        else:
            core_train = [
                {
                    "id": r["id"],
                    "category": r.get("source_category", "unknown"),
                    "prompt": r["prompt"],
                    "answer": r["answer"],
                }
                for r in train_records
                if r.get("task_family") == "text_core"
            ]
        pool = all_experts(
            train_records=core_train,
            root=root,
            require_real_checkpoints=enforce_real,
        )

    router_dir = root / suite_cfg.get("router_dir", "artifacts/routers/router-v4")
    resolved_router = (
        router_artifact if router_artifact is not None else load_router_artifact(router_dir)
    )
    router_sha = (
        sha256_file(router_dir / "router.json")
        if (router_dir / "router.json").is_file()
        else None
    )

    core_cal_path = root / suite_cfg.get(
        "core_calibrator_artifact", "artifacts/calibration/calibrator-v3.json"
    )
    resolved_core_cal = core_calibrator
    core_cal_sha = None
    if resolved_core_cal is None and core_cal_path.is_file():
        resolved_core_cal = load_calibrator_artifact(core_cal_path)
    if core_cal_path.is_file():
        core_cal_sha = sha256_file(core_cal_path)

    mm_cal_path = root / suite_cfg.get(
        "multimodal_calibrator_artifact", "artifacts/calibration/calibrator-v4.json"
    )
    resolved_mm_cal = multimodal_calibrator
    mm_cal_sha = None
    if resolved_mm_cal is None:
        if is_test:
            if mm_cal_path.is_file():
                resolved_mm_cal = load_calibrator_artifact(mm_cal_path)
                mm_cal_sha = sha256_file(mm_cal_path)
        else:
            resolved_mm_cal, mm_cal_sha = fit_multimodal_calibrator(
                val_cal_records, pool, resolved_core_cal, mm_cal_path
            )
    elif mm_cal_path.is_file():
        mm_cal_sha = sha256_file(mm_cal_path)

    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except ImportError:
        pass

    router_thresh = float(
        suite_cfg.get(
            "router_confidence_threshold",
            resolved_router.get("confidence_threshold", 0.50),
        )
    )
    consensus_thresh = float(suite_cfg.get("consensus_confidence_threshold", 0.20))
    cost_weight = float(suite_cfg.get("cost_weight", resolved_router.get("cost_weight", 0.15)))
    expensive_thresh = float(suite_cfg.get("expensive_cost_threshold", 0.25))
    expert_costs = dict(_DEFAULT_EXPERT_COSTS)
    expert_costs.update(
        {k: float(v) for k, v in resolved_router.get("expert_costs", {}).items()}
    )

    seeds = [int(s) for s in suite_cfg.get("bootstrap_seeds", [1337, 2027, 31415])]
    iterations = int(suite_cfg.get("bootstrap_iterations", 1000))

    results: dict[str, Any] = {}
    correct_by_variant: dict[str, list[int]] = {}
    for variant in suite_cfg["variants"]:
        res = _evaluate_multimodal_variant(
            eval_records,
            variant,
            pool,
            router_artifact=resolved_router,
            core_calibrator=resolved_core_cal,
            multimodal_calibrator=resolved_mm_cal,
            router_confidence_threshold=router_thresh,
            consensus_confidence_threshold=consensus_thresh,
            cost_weight=cost_weight,
            expensive_cost_threshold=expensive_thresh,
            expert_costs=expert_costs,
        )
        samples = res.pop("correct_samples")
        correct_by_variant[variant] = samples
        res["bootstrap_task_accuracy_95ci"] = list(
            _bootstrap_interval(samples, seeds, iterations)
        )
        results[variant] = res

    valid_eval_records = [r for r in eval_records if not r.get("corrupt", False)]
    valid_train_records = [r for r in train_records if not r.get("corrupt", False)]
    baselines = compute_empirical_baselines(
        valid_eval_records, valid_train_records, seed=seeds[0]
    )

    mr = results["multimodal-router"]
    rule = results["modality-rule"]
    all_exp = results["all-experts"]
    paired_ci = _paired_bootstrap_interval(
        correct_by_variant["multimodal-router"],
        correct_by_variant["modality-rule"],
        seeds,
        iterations,
    )
    calls_ratio = (
        all_exp["calls_per_request"] / mr["calls_per_request"]
        if mr["calls_per_request"] > 0
        else 0.0
    )
    params_ratio = (
        all_exp["mean_active_parameters"] / mr["mean_active_parameters"]
        if mr["mean_active_parameters"] > 0
        else 0.0
    )
    gate_eval = {
        "beats_modality_rule_accuracy": bool(
            mr["task_accuracy"] > rule["task_accuracy"]
            and mr["bootstrap_task_accuracy_95ci"][0] > rule["bootstrap_task_accuracy_95ci"][1]
        ),
        "beats_modality_rule_paired_95ci": bool(paired_ci[0] > 0.0),
        "paired_accuracy_delta_vs_modality_rule_95ci": list(paired_ci),
        "beats_modality_rule_utility": bool(
            mr["cost_adjusted_utility"] > rule["cost_adjusted_utility"]
        ),
        "within_2pp_of_all_experts": bool(
            (all_exp["task_accuracy"] - mr["task_accuracy"]) <= 0.02
        ),
        "calls_reduction_ge_5x": bool(calls_ratio >= 5.0),
        "active_params_reduction_ge_4x": bool(params_ratio >= 4.0),
        "irrelevant_expensive_call_rate_lt_5pct": bool(
            mr["irrelevant_expensive_call_rate"] < 0.05
        ),
        "corrupt_fault_isolation_100pct": bool(mr["corrupt_fault_isolation_rate"] == 1.0),
        "calls_reduction_ratio": calls_ratio,
        "active_params_reduction_ratio": params_ratio,
    }
    gate_eval["all_adr0008_gates_passed"] = all(
        gate_eval[k]
        for k in (
            "beats_modality_rule_paired_95ci",
            "beats_modality_rule_utility",
            "within_2pp_of_all_experts",
            "calls_reduction_ge_5x",
            "active_params_reduction_ge_4x",
            "irrelevant_expensive_call_rate_lt_5pct",
            "corrupt_fault_isolation_100pct",
        )
    )

    return {
        "suite": suite,
        "benchmark": suite_cfg["benchmark"],
        "split": target_split,
        "require_real_checkpoints": enforce_real,
        "router_confidence_threshold": router_thresh,
        "consensus_confidence_threshold": consensus_thresh,
        "cost_weight": cost_weight,
        "exact_formalized_preserves_calibrated_conf": True,
        "manifest_sha256": sha256_file(manifest_path),
        "split_sha256": manifest["splits"][target_split]["sha256"],
        "router_sha256": router_sha,
        "core_calibrator_sha256": core_cal_sha,
        "multimodal_calibrator_sha256": mm_cal_sha,
        "peak_memory_bytes": _peak_cuda_memory_bytes(),
        "empirical_baselines": baselines,
        "bootstrap": {
            "seeds": seeds,
            "iterations": iterations,
            "interval": "percentile-95",
        },
        "results": results,
        "gate_evaluation": gate_eval,
    }
