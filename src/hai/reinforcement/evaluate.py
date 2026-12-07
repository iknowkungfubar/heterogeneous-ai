from __future__ import annotations

import json
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

from hai.calibration.engine import calibration_metrics
from hai.common.checkpoints import write_sha256_sidecar
from hai.data.pipeline import sha256_file
from hai.evaluation.ablation import _percentile, compute_empirical_baselines
from hai.evaluation.multimodal_benchmark import read_multimodal_split
from hai.evaluation.multimodal_system import (
    _resolve_calibrated_confidence,
    modality_rule_select,
)
from hai.experts.protocol import ExpertAdapter
from hai.reinforcement.baselines import (
    load_benchmark_and_calibrators,
    load_xgboost_router,
    route_with_xgboost,
)
from hai.reinforcement.env import (
    EXPERT_ORDER,
    OrchestrationEnv,
    OrchestrationSecurityError,
    ReinforcementError,
    compute_episode_reward,
    load_rl_config,
)
from hai.reinforcement.policy import NumpyActorCriticPolicy, load_numpy_policy
from hai.routing.router import (
    _DEFAULT_EXPERT_COSTS,
    load_router_artifact,
    route_prompt_with_artifact,
)
from hai.verification.layer import evidence_hierarchy_consensus, verify_inference_result

SUPPORTED_BASELINES = frozenset({"static", "router-v4", "xgboost", "all-experts"})


def _peak_cuda_memory_bytes() -> int:
    if "torch" not in sys.modules:
        return 0
    import torch

    if torch.cuda.is_available():
        return int(torch.cuda.max_memory_allocated())
    return 0


def _reset_cuda_peak_memory() -> None:
    if "torch" not in sys.modules:
        return
    import torch

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def _bootstrap_interval_float(
    values: list[float] | list[int],
    seeds: list[int],
    iterations: int,
) -> list[float]:
    if not values:
        return [0.0, 0.0]
    estimates: list[float] = []
    n = len(values)
    for seed in seeds:
        rng = random.Random(seed)
        for _ in range(iterations):
            sample = [float(values[rng.randrange(n)]) for _ in range(n)]
            estimates.append(sum(sample) / n)
    return [float(_percentile(estimates, 0.025)), float(_percentile(estimates, 0.975))]


def _paired_bootstrap_float(
    a_values: list[float] | list[int],
    b_values: list[float] | list[int],
    seeds: list[int],
    iterations: int,
) -> list[float]:
    if not a_values or len(a_values) != len(b_values):
        return [0.0, 0.0]
    deltas = [float(a) - float(b) for a, b in zip(a_values, b_values, strict=True)]
    estimates: list[float] = []
    n = len(deltas)
    for seed in seeds:
        rng = random.Random(seed)
        for _ in range(iterations):
            sample = [deltas[rng.randrange(n)] for _ in range(n)]
            estimates.append(sum(sample) / n)
    return [float(_percentile(estimates, 0.025)), float(_percentile(estimates, 0.975))]


def _summarize_variant(
    *,
    all_rewards: list[float],
    valid_rewards: list[float],
    valid_correct: list[int],
    valid_accepted: int,
    valid_abstained: int,
    valid_verified_correct: int,
    valid_calls: list[int],
    valid_costs: list[float],
    valid_utilities: list[float],
    valid_params: list[int],
    irrelevant_expensive_reqs: int,
    latencies: list[float],
    cal_scores: list[float],
    cal_labels: list[int],
    decision_scores: list[float],
    decision_labels: list[int],
    fam_correct: dict[str, int],
    fam_total: dict[str, int],
    fam_calls: dict[str, list[int]],
    corrupt_total: int,
    corrupt_isolated: int,
    traces: list[dict[str, Any]],
    cost_weight: float,
    seeds: list[int],
    iterations: int,
    guard_violations: int = 0,
) -> dict[str, Any]:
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
        "mean_orchestration_reward": sum(all_rewards) / len(all_rewards) if all_rewards else 0.0,
        "valid_mean_orchestration_reward": (
            sum(valid_rewards) / len(valid_rewards) if valid_rewards else 0.0
        ),
        "bootstrap_reward_95ci": _bootstrap_interval_float(all_rewards, seeds, iterations),
        "task_accuracy": task_acc,
        "bootstrap_task_accuracy_95ci": _bootstrap_interval_float(
            valid_correct, seeds, iterations
        ),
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
        "guard_violations": int(guard_violations),
        "decision_trace": traces,
        "_all_rewards": all_rewards,
        "_valid_correct": valid_correct,
        "_valid_utilities": valid_utilities,
    }


def _evaluate_rl_policy_live(
    records: list[dict[str, Any]],
    policy: NumpyActorCriticPolicy,
    cfg: dict[str, Any],
    experts: dict[str, ExpertAdapter],
    core_calibrator: dict[str, Any] | None,
    multimodal_calibrator: dict[str, Any] | None,
    expert_costs: dict[str, float],
    seeds: list[int],
    iterations: int,
) -> dict[str, Any]:
    env = OrchestrationEnv(
        cfg,
        policy.feature_mean,
        policy.feature_std,
        experts=experts,
        core_calibrator=core_calibrator,
        multimodal_calibrator=multimodal_calibrator,
        expert_costs=expert_costs,
    )
    cost_weight = float(cfg["cost_weight"])
    expensive_thresh = float(cfg["expensive_cost_threshold"])

    all_rewards: list[float] = []
    valid_rewards: list[float] = []
    valid_correct: list[int] = []
    valid_accepted = 0
    valid_abstained = 0
    valid_verified_correct = 0
    valid_calls: list[int] = []
    valid_costs: list[float] = []
    valid_utilities: list[float] = []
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
    guard_violations = 0
    traces: list[dict[str, Any]] = []

    for rec in records:
        is_corrupt = bool(rec.get("corrupt", False))
        fam = str(rec.get("task_family", "unknown"))
        obs, mask = env.reset(rec, cached_outcomes=None, compute_reward=True)
        done = False
        info: dict[str, Any] = {}
        rew = 0.0
        while not done:
            act = policy.act(obs, mask)
            try:
                env.guard.validate_action(act, mask)
            except OrchestrationSecurityError:
                guard_violations += 1
                raise
            obs, rew, done, info = env.step(act)
            mask = info["action_mask"]

        all_rewards.append(float(rew))
        latencies.extend(info["latencies_ms"])
        called = list(info["called_experts"])
        final_status = str(info["final_status"])

        if is_corrupt:
            corrupt_total += 1
            if final_status in {"abstain", "error"}:
                corrupt_isolated += 1
        else:
            valid_rewards.append(float(rew))
            fam_total[fam] += 1
            fam_calls[fam].append(len(called))
            valid_calls.append(len(called))
            req_cost = float(info["cum_cost"])
            valid_costs.append(req_cost)
            valid_params.append(int(info["active_parameters"]))
            cal_scores.extend(info["cal_scores"])
            cal_labels.extend(info["cal_labels"])

            relevant = set(rec.get("relevant_experts", []))
            if any(
                float(expert_costs.get(eid, 0.5)) >= expensive_thresh and eid not in relevant
                for eid in called
            ):
                irrelevant_expensive_reqs += 1

            if final_status in {"verified", "calibrated"}:
                valid_accepted += 1
                is_ok = int(info["is_correct"])
                valid_correct.append(is_ok)
                valid_utilities.append(float(is_ok) - cost_weight * req_cost)
                fam_correct[fam] += is_ok
                if final_status == "verified":
                    valid_verified_correct += is_ok
                decision_scores.append(float(info["confidence"]))
                decision_labels.append(is_ok)
            else:
                valid_abstained += 1
                valid_correct.append(0)
                valid_utilities.append(0.0 - cost_weight * req_cost)

        if len(traces) < 10:
            traces.append(
                {
                    "task_id": rec["id"],
                    "task_family": fam,
                    "corrupt": is_corrupt,
                    "decision": final_status,
                    "strength": info["strength"],
                    "experts_called": called,
                }
            )

    return _summarize_variant(
        all_rewards=all_rewards,
        valid_rewards=valid_rewards,
        valid_correct=valid_correct,
        valid_accepted=valid_accepted,
        valid_abstained=valid_abstained,
        valid_verified_correct=valid_verified_correct,
        valid_calls=valid_calls,
        valid_costs=valid_costs,
        valid_utilities=valid_utilities,
        valid_params=valid_params,
        irrelevant_expensive_reqs=irrelevant_expensive_reqs,
        latencies=latencies,
        cal_scores=cal_scores,
        cal_labels=cal_labels,
        decision_scores=decision_scores,
        decision_labels=decision_labels,
        fam_correct=fam_correct,
        fam_total=fam_total,
        fam_calls=fam_calls,
        corrupt_total=corrupt_total,
        corrupt_isolated=corrupt_isolated,
        traces=traces,
        cost_weight=cost_weight,
        seeds=seeds,
        iterations=iterations,
        guard_violations=guard_violations,
    )


def _evaluate_baseline_live(
    records: list[dict[str, Any]],
    variant: str,
    cfg: dict[str, Any],
    experts: dict[str, ExpertAdapter],
    *,
    router_v4_artifact: dict[str, Any] | None,
    xgb_artifact: dict[str, Any] | None,
    core_calibrator: dict[str, Any] | None,
    multimodal_calibrator: dict[str, Any] | None,
    expert_costs: dict[str, float],
    seeds: list[int],
    iterations: int,
) -> dict[str, Any]:
    available = set(experts)
    cost_weight = float(cfg["cost_weight"])
    consensus_thresh = float(cfg["consensus_confidence_threshold"])
    expensive_thresh = float(cfg["expensive_cost_threshold"])

    all_rewards: list[float] = []
    valid_rewards: list[float] = []
    valid_correct: list[int] = []
    valid_accepted = 0
    valid_abstained = 0
    valid_verified_correct = 0
    valid_calls: list[int] = []
    valid_costs: list[float] = []
    valid_utilities: list[float] = []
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
        prompt = str(rec["prompt"])

        if variant == "static":
            selected_ids = modality_rule_select(prompt, available)
        elif variant == "router-v4":
            if router_v4_artifact is None:
                raise ReinforcementError("router-v4 artifact required for baseline evaluation")
            route = route_prompt_with_artifact(
                router_v4_artifact,
                prompt,
                confidence_threshold=float(router_v4_artifact.get("confidence_threshold", 0.20)),
                cost_weight=cost_weight,
                available_experts=available,
            )
            selected_ids = list(route["selected_experts"])
        elif variant == "xgboost":
            if xgb_artifact is None:
                raise ReinforcementError("xgboost-router-v1 artifact required for baseline")
            route = route_with_xgboost(xgb_artifact, prompt, available_experts=available)
            selected_ids = list(route["selected_experts"])
        elif variant == "all-experts":
            selected_ids = [eid for eid in EXPERT_ORDER if eid in available]
        else:
            raise ReinforcementError(f"unsupported baseline variant: {variant!r}")

        req_cost = sum(float(expert_costs.get(eid, 0.5)) for eid in selected_ids)
        if not selected_ids:
            rew = compute_episode_reward(
                "abstain", "none", False, is_corrupt, [], expert_costs, cfg
            )
            all_rewards.append(float(rew))
            if is_corrupt:
                corrupt_total += 1
                corrupt_isolated += 1
            else:
                valid_rewards.append(float(rew))
                fam_total[fam] += 1
                fam_calls[fam].append(0)
                valid_abstained += 1
                valid_correct.append(0)
                valid_calls.append(0)
                valid_costs.append(0.0)
                valid_utilities.append(0.0)
                valid_params.append(0)
            if len(traces) < 10:
                traces.append(
                    {
                        "task_id": rec["id"],
                        "task_family": fam,
                        "corrupt": is_corrupt,
                        "decision": "abstain",
                        "strength": "none",
                        "experts_called": [],
                    }
                )
            continue

        candidates = []
        req_params = 0
        had_error = False
        for eid in selected_ids:
            try:
                res = experts[eid].answer(rec["id"], prompt)
            except Exception:
                had_error = True
                continue
            if res.status == "error":
                had_error = True
            if res.latency_ms is not None:
                latencies.append(float(res.latency_ms))
            req_params += int(res.metadata.get("active_parameters", 0))
            chk = verify_inference_result(prompt, res)
            cal_conf = _resolve_calibrated_confidence(
                eid, res, chk, core_calibrator, multimodal_calibrator
            )
            candidates.append((res, chk, cal_conf))
            if not is_corrupt and res.status == "ok" and res.answer is not None:
                cal_scores.append(float(cal_conf))
                cal_labels.append(int(res.answer == rec["answer"]))

        decision = evidence_hierarchy_consensus(
            candidates,
            confidence_threshold=consensus_thresh,
            preserve_formalized_confidence=True,
        )
        final_status = str(decision["status"])
        if final_status in {"abstain", "conflict"} and had_error:
            final_status = "error"
        strength = str(decision["strength"])
        is_ok = (
            not is_corrupt
            and final_status in {"verified", "calibrated"}
            and decision["answer"] == rec["answer"]
        )
        rew = compute_episode_reward(
            final_status, strength, is_ok, is_corrupt, selected_ids, expert_costs, cfg
        )
        all_rewards.append(float(rew))

        if is_corrupt:
            corrupt_total += 1
            if final_status in {"abstain", "error"}:
                corrupt_isolated += 1
        else:
            valid_rewards.append(float(rew))
            fam_total[fam] += 1
            fam_calls[fam].append(len(selected_ids))
            valid_calls.append(len(selected_ids))
            valid_costs.append(req_cost)
            valid_params.append(req_params)
            relevant = set(rec.get("relevant_experts", []))
            if any(
                float(expert_costs.get(eid, 0.5)) >= expensive_thresh and eid not in relevant
                for eid in selected_ids
            ):
                irrelevant_expensive_reqs += 1
            if final_status in {"verified", "calibrated"}:
                valid_accepted += 1
                ok_int = int(is_ok)
                valid_correct.append(ok_int)
                valid_utilities.append(float(ok_int) - cost_weight * req_cost)
                fam_correct[fam] += ok_int
                if final_status == "verified":
                    valid_verified_correct += ok_int
                decision_scores.append(float(decision["confidence"]))
                decision_labels.append(ok_int)
            else:
                valid_abstained += 1
                valid_correct.append(0)
                valid_utilities.append(0.0 - cost_weight * req_cost)

        if len(traces) < 10:
            traces.append(
                {
                    "task_id": rec["id"],
                    "task_family": fam,
                    "corrupt": is_corrupt,
                    "decision": final_status,
                    "strength": strength,
                    "experts_called": selected_ids,
                }
            )

    return _summarize_variant(
        all_rewards=all_rewards,
        valid_rewards=valid_rewards,
        valid_correct=valid_correct,
        valid_accepted=valid_accepted,
        valid_abstained=valid_abstained,
        valid_verified_correct=valid_verified_correct,
        valid_calls=valid_calls,
        valid_costs=valid_costs,
        valid_utilities=valid_utilities,
        valid_params=valid_params,
        irrelevant_expensive_reqs=irrelevant_expensive_reqs,
        latencies=latencies,
        cal_scores=cal_scores,
        cal_labels=cal_labels,
        decision_scores=decision_scores,
        decision_labels=decision_labels,
        fam_correct=fam_correct,
        fam_total=fam_total,
        fam_calls=fam_calls,
        corrupt_total=corrupt_total,
        corrupt_isolated=corrupt_isolated,
        traces=traces,
        cost_weight=cost_weight,
        seeds=seeds,
        iterations=iterations,
    )


def evaluate_rl_orchestration(
    config_path: Path,
    root: Path,
    *,
    environment: str = "orchestration-v1",
    split: str = "validation",
    against: tuple[str, ...] | list[str] = ("static", "router-v4", "xgboost", "all-experts"),
    experts: dict[str, ExpertAdapter] | None = None,
    core_calibrator: dict[str, Any] | None = None,
    multimodal_calibrator: dict[str, Any] | None = None,
    router_v4_artifact: dict[str, Any] | None = None,
    require_real_checkpoints: bool = False,
) -> dict[str, Any]:
    """Evaluate rl-router-v1 live end-to-end against baselines on validation_eval or frozen TEST."""
    if environment != "orchestration-v1":
        raise ReinforcementError(f"unsupported RL environment: {environment!r}")
    if split not in {"validation", "test"}:
        raise ReinforcementError(f"unsupported evaluation split: {split!r}")

    against_list = [item.strip() for item in against if item.strip()]
    unknown = [b for b in against_list if b not in SUPPORTED_BASELINES]
    if unknown:
        raise ReinforcementError(f"unsupported baseline(s) in --against: {unknown}")

    cfg = load_rl_config(config_path)
    enforce_real = bool(require_real_checkpoints)
    ctx = load_benchmark_and_calibrators(
        cfg,
        root,
        experts=experts,
        core_calibrator=core_calibrator,
        multimodal_calibrator=multimodal_calibrator,
        require_real_checkpoints=enforce_real,
    )
    manifest = ctx["manifest"]
    pool = ctx["experts"]
    train_records = ctx["train_records"]
    target_split = "test" if split == "test" else "validation_eval"
    eval_records = read_multimodal_split(root, manifest, target_split)

    rl_dir = root / cfg["rl_output_dir"]
    rl_policy = load_numpy_policy(rl_dir)

    resolved_r4 = router_v4_artifact
    r4_sha = None
    if "router-v4" in against_list:
        r4_dir = root / cfg["router_v4_dir"]
        if resolved_r4 is None:
            resolved_r4 = load_router_artifact(r4_dir)
        if (r4_dir / "router.json").is_file():
            r4_sha = sha256_file(r4_dir / "router.json")

    xgb_artifact = None
    xgb_sha = None
    if "xgboost" in against_list:
        xgb_dir = root / cfg["xgb_output_dir"]
        xgb_artifact = load_xgboost_router(xgb_dir)
        xgb_sha = sha256_file(xgb_dir / "xgb_router.json")

    expert_costs = dict(_DEFAULT_EXPERT_COSTS)
    if resolved_r4 is not None and isinstance(resolved_r4.get("expert_costs"), dict):
        expert_costs.update({k: float(v) for k, v in resolved_r4["expert_costs"].items()})

    seeds = [int(s) for s in cfg["bootstrap_seeds"]]
    iterations = int(cfg["bootstrap_iterations"])

    _reset_cuda_peak_memory()

    rl_res = _evaluate_rl_policy_live(
        eval_records,
        rl_policy,
        cfg,
        pool,
        ctx["core_calibrator"],
        ctx["multimodal_calibrator"],
        expert_costs,
        seeds,
        iterations,
    )
    results: dict[str, dict[str, Any]] = {"rl-router-v1": rl_res}
    for baseline in against_list:
        results[baseline] = _evaluate_baseline_live(
            eval_records,
            baseline,
            cfg,
            pool,
            router_v4_artifact=resolved_r4,
            xgb_artifact=xgb_artifact,
            core_calibrator=ctx["core_calibrator"],
            multimodal_calibrator=ctx["multimodal_calibrator"],
            expert_costs=expert_costs,
            seeds=seeds,
            iterations=iterations,
        )

    rl_rewards = rl_res.pop("_all_rewards")
    rl_correct = rl_res.pop("_valid_correct")
    rl_utils = rl_res.pop("_valid_utilities")

    paired_reward_95ci: dict[str, list[float]] = {}
    paired_utility_95ci: dict[str, list[float]] = {}
    paired_accuracy_95ci: dict[str, list[float]] = {}
    for baseline in against_list:
        b_res = results[baseline]
        b_rewards = b_res.pop("_all_rewards")
        b_correct = b_res.pop("_valid_correct")
        b_utils = b_res.pop("_valid_utilities")
        paired_reward_95ci[baseline] = _paired_bootstrap_float(
            rl_rewards, b_rewards, seeds, iterations
        )
        paired_utility_95ci[baseline] = _paired_bootstrap_float(
            rl_utils, b_utils, seeds, iterations
        )
        paired_accuracy_95ci[baseline] = _paired_bootstrap_float(
            rl_correct, b_correct, seeds, iterations
        )

    valid_eval_records = [r for r in eval_records if not r.get("corrupt", False)]
    valid_train_records = [r for r in train_records if not r.get("corrupt", False)]
    empirical = compute_empirical_baselines(
        valid_eval_records, valid_train_records, seed=seeds[0]
    )

    gate_1 = bool(rl_res["guard_violations"] == 0 and rl_res["corrupt_fault_isolation_rate"] == 1.0)
    gate_2 = bool(
        manifest.get("source_overlap_with_train") is False
        and (split != "test" or enforce_real)
    )
    gate_3 = all(b in results for b in against_list)

    calls_reduction_vs_all = (
        results["all-experts"]["calls_per_request"] / rl_res["calls_per_request"]
        if ("all-experts" in results and rl_res["calls_per_request"] > 0.0)
        else 0.0
    )
    beats_static_reward = (
        paired_reward_95ci["static"][0] > 0.0 if "static" in results else True
    )
    beats_static_utility = (
        paired_utility_95ci["static"][0] > 0.0 if "static" in results else True
    )
    beats_all_reward = (
        paired_reward_95ci["all-experts"][0] > 0.0 if "all-experts" in results else True
    )
    beats_all_utility = (
        paired_utility_95ci["all-experts"][0] > 0.0 if "all-experts" in results else True
    )
    calls_ge_5x = calls_reduction_vs_all >= 5.0 if "all-experts" in results else True
    irrel_lt_5pct = rl_res["irrelevant_expensive_call_rate"] < 0.05
    gate_4 = bool(
        beats_static_reward
        and beats_static_utility
        and beats_all_reward
        and beats_all_utility
        and calls_ge_5x
        and irrel_lt_5pct
    )
    mandatory_gates_passed = bool(gate_1 and gate_2 and gate_3 and gate_4)

    supervised_present = [b for b in ("router-v4", "xgboost") if b in results]
    clears_supervised: dict[str, bool] = {}
    for b in supervised_present:
        beats_r = paired_reward_95ci[b][0] > 0.0
        matches_with_savings = (
            rl_res["mean_orchestration_reward"] >= results[b]["mean_orchestration_reward"] - 0.005
            and (
                rl_res["mean_cost"] <= 0.85 * results[b]["mean_cost"]
                or rl_res["calls_per_request"] <= 0.85 * results[b]["calls_per_request"]
            )
        )
        clears_supervised[b] = bool(beats_r or matches_with_savings)

    selective_within_2pp = (
        (results["all-experts"]["selective_accuracy"] - rl_res["selective_accuracy"]) <= 0.02
        if "all-experts" in results
        else True
    )
    rl_promoted = bool(
        mandatory_gates_passed
        and bool(supervised_present)
        and all(clears_supervised.values())
        and selective_within_2pp
    )

    if rl_promoted:
        retained_default_router = "rl-router-v1"
        rationale = (
            "rl-router-v1 cleared Mandatory Gates 1-4 and outperformed all supervised routers "
            "with statistical significance or >=15% compute savings."
        )
    else:
        if supervised_present:
            best_sup = max(
                supervised_present,
                key=lambda name: (
                    results[name]["mean_orchestration_reward"],
                    results[name]["cost_adjusted_utility"],
                ),
            )
            retained_default_router = (
                "xgboost-router-v1" if best_sup == "xgboost" else "router-v4"
            )
        else:
            retained_default_router = "router-v4"
        if not mandatory_gates_passed:
            rationale = (
                "Mandatory Gates 1-4 did not all pass; rl-router-v1 is not promoted "
                f"and {retained_default_router} remains default."
            )
        else:
            rationale = (
                "rl-router-v1 cleared Mandatory Gates 1-4 cleanly (safe, bug-free constrained RL) "
                "but did not justify complexity over simpler supervised routing under ADR-0011 §4; "
                f"honestly rejecting RL as default and retaining {retained_default_router}."
            )

    out_dir = root / cfg["output_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / f"orchestration-eval-{split}.json"

    report: dict[str, Any] = {
        "environment": environment,
        "benchmark": "multimodal-routing-v1",
        "split": target_split,
        "require_real_checkpoints": enforce_real,
        "manifest_sha256": ctx["manifest_sha256"],
        "split_sha256": manifest["splits"][target_split]["sha256"],
        "rl_router_sha256": (
            sha256_file(rl_dir / "policy_weights.npz")
            if (rl_dir / "policy_weights.npz").is_file()
            else None
        ),
        "rl_checkpoint_sha256": (
            sha256_file(rl_dir / "checkpoint.pt") if (rl_dir / "checkpoint.pt").is_file() else None
        ),
        "router_v4_sha256": r4_sha,
        "xgb_router_sha256": xgb_sha,
        "core_calibrator_sha256": ctx["core_calibrator_sha256"],
        "multimodal_calibrator_sha256": ctx["multimodal_calibrator_sha256"],
        "peak_memory_bytes": _peak_cuda_memory_bytes(),
        "bootstrap": {"seeds": seeds, "iterations": iterations, "interval": "percentile-95"},
        "empirical_baselines": empirical,
        "results": results,
        "paired_95ci_vs_baselines": {
            "reward": paired_reward_95ci,
            "utility": paired_utility_95ci,
            "task_accuracy": paired_accuracy_95ci,
        },
        "gate_evaluation": {
            "gate_1_sandbox_and_corrupt_isolation": gate_1,
            "gate_2_split_and_provenance": gate_2,
            "gate_3_complete_comparison": gate_3,
            "gate_4_non_trivial_competence": gate_4,
            "beats_static_reward_paired_95ci": beats_static_reward,
            "beats_static_utility_paired_95ci": beats_static_utility,
            "beats_all_experts_reward_paired_95ci": beats_all_reward,
            "beats_all_experts_utility_paired_95ci": beats_all_utility,
            "calls_reduction_vs_all_experts": calls_reduction_vs_all,
            "calls_reduction_ge_5x": calls_ge_5x,
            "irrelevant_expensive_call_rate_lt_5pct": irrel_lt_5pct,
            "all_mandatory_gates_passed": mandatory_gates_passed,
            "clears_supervised_baselines": clears_supervised,
            "selective_accuracy_within_2pp_of_all_experts": selective_within_2pp,
        },
        "promotion_decision": {
            "rl_promoted": rl_promoted,
            "retained_default_router": retained_default_router,
            "rationale": rationale,
        },
        "report_path": str(report_path),
    }

    report_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    report_sha = write_sha256_sidecar(report_path)
    report["report_sha256"] = report_sha
    return report
