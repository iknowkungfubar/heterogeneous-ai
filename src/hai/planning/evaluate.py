from __future__ import annotations

import json
import random
import statistics
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from hai.common.checkpoints import write_sha256_sidecar
from hai.planning.counterfactual import evaluate_counterfactual_benchmark
from hai.planning.search import (
    EXACT_PROVENANCE,
    SIMULATION_PROVENANCE,
    SIMULATION_SOURCE_TYPE,
    PlanningError,
    PlanResult,
    execute_plan_in_env,
    plan_astar,
    plan_bfs,
    plan_random_walk,
)
from hai.planning.world_search import plan_world_model_search
from hai.world.gridworld import (
    AGENT,
    BOX,
    GOAL,
    HAZARD,
    KEY,
    LOCKED_DOOR,
    PLANES,
    WALL,
    WorldDataError,
    layout_hash,
    load_gridworld_split,
    validate_state_invariants,
)
from hai.world.rollouts import bootstrap_ci, paired_bootstrap_delta_ci


def _percentile(values: Sequence[float], fraction: float) -> float:
    ordered = sorted(float(v) for v in values)
    if not ordered:
        return 0.0
    pos = (len(ordered) - 1) * fraction
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    w = pos - lo
    return ordered[lo] * (1.0 - w) + ordered[hi] * w


def _resolve_repo_path(root: Path, rel_path: str | Path) -> Path:
    candidate = Path(rel_path)
    if candidate.is_absolute():
        resolved_root = root.resolve()
        resolved = candidate.resolve()
        if resolved != resolved_root and resolved_root not in resolved.parents:
            raise PlanningError(f"path escapes repository root: {rel_path}")
        return resolved
    resolved_root = root.resolve()
    resolved = (resolved_root / candidate).resolve()
    if resolved != resolved_root and resolved_root not in resolved.parents:
        raise PlanningError(f"path escapes repository root: {rel_path}")
    return resolved


def load_planning_config(config_path: Path) -> dict[str, Any]:
    """Load and validate a P27 planning YAML configuration."""
    if not config_path.is_file():
        raise PlanningError(f"planning config not found: {config_path}")
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise PlanningError(f"planning config must be a YAML mapping: {config_path}")
    if cfg.get("environment") != "gridworld":
        raise PlanningError("planning config environment must be 'gridworld'")
    return cfg


def load_unique_gridworld_layouts(dataset_dir: Path, split: str) -> dict[str, Any]:
    """Load checksum-verified unique GridWorld starting layouts with zero train overlap."""
    if split not in {"validation", "test"}:
        raise PlanningError(f"evaluation split must be 'validation' or 'test', got {split!r}")

    try:
        train_split = load_gridworld_split(dataset_dir, "train")
        eval_split_name = "validation_eval" if split == "validation" else "test"
        eval_split = load_gridworld_split(dataset_dir, eval_split_name)
        val_cal_split = load_gridworld_split(dataset_dir, "validation_cal")
        val_eval_split = (
            eval_split
            if eval_split_name == "validation_eval"
            else load_gridworld_split(dataset_dir, "validation_eval")
        )
    except WorldDataError as exc:
        raise PlanningError(str(exc)) from exc

    manifest = eval_split["manifest"]
    if manifest.get("source_overlap_with_train") is not False:
        raise PlanningError("gridworld manifest must declare source_overlap_with_train: false")

    train_hashes = set(train_split["layout_hashes"])
    val_cal_hashes = set(val_cal_split["layout_hashes"])
    val_eval_hashes = set(val_eval_split["layout_hashes"])
    target_hashes = set(eval_split["layout_hashes"])

    if not train_hashes.isdisjoint(target_hashes):
        raise PlanningError(f"{eval_split_name} layouts overlap with train")
    if split == "validation" and not val_cal_hashes.isdisjoint(target_hashes):
        raise PlanningError("validation_eval layouts overlap with validation_cal")
    if split == "test" and not (val_cal_hashes | val_eval_hashes).isdisjoint(target_hashes):
        raise PlanningError("test layouts overlap with validation")

    seen: set[str] = set()
    layouts: list[tuple[str, np.ndarray]] = []
    states_arr = eval_split["states"]
    for idx, lhash in enumerate(eval_split["layout_hashes"]):
        if lhash not in seen:
            seen.add(lhash)
            layouts.append((lhash, np.asarray(states_arr[idx, 0], dtype=np.uint8)))

    return {
        "dataset_id": str(manifest.get("dataset_id", "gridworld-v1")),
        "manifest_sha256": str(eval_split["manifest_sha256"]),
        "source_overlap_with_train": False,
        "evaluated_partition": eval_split_name,
        "eval_split_sha256": str(eval_split["split_sha256"]),
        "layouts": layouts,
        "all_known_hashes": train_hashes | val_cal_hashes | val_eval_hashes | target_hashes,
    }


def generate_long_horizon_stress_layouts(
    *,
    count: int,
    min_bfs_steps: int = 10,
    max_steps: int = 24,
    seed: int = 10001,
    exclude_hashes: set[str] | None = None,
) -> list[tuple[str, np.ndarray]]:
    """Deterministically generate unseen long-horizon key-door 8x8 layouts (L >= min_bfs_steps)."""
    if count <= 0:
        return []
    rng = random.Random(int(seed))
    seen: set[str] = set(exclude_hashes or ())
    layouts: list[tuple[str, np.ndarray]] = []
    attempts = 0
    max_attempts = max(5000, count * 200)

    while len(layouts) < count and attempts < max_attempts:
        attempts += 1
        state = np.zeros((len(PLANES), 8, 8), dtype=np.uint8)
        state[WALL, 0, :] = 1
        state[WALL, -1, :] = 1
        state[WALL, :, 0] = 1
        state[WALL, :, -1] = 1

        wall_col = rng.choice((3, 4))
        door_row = rng.randint(1, 6)
        for r in range(1, 7):
            if r != door_row:
                state[WALL, r, wall_col] = 1
        state[LOCKED_DOOR, door_row, wall_col] = 1

        left = [(r, c) for r in range(1, 7) for c in range(1, wall_col)]
        right = [(r, c) for r in range(1, 7) for c in range(wall_col + 1, 7)]
        ar, ac = rng.choice(left)
        kr, kc = rng.choice([pt for pt in left if pt != (ar, ac)])
        br, bc = rng.choice([pt for pt in left if pt not in {(ar, ac), (kr, kc)}])
        gr, gc = rng.choice(right)
        hr, hc = rng.choice([pt for pt in right if pt != (gr, gc)])

        state[AGENT, ar, ac] = 1
        state[KEY, kr, kc] = 1
        state[BOX, br, bc] = 1
        state[GOAL, gr, gc] = 1
        state[HAZARD, hr, hc] = 1

        ok, _ = validate_state_invariants(state)
        if not ok:
            continue
        lhash = layout_hash(state)
        if lhash in seen:
            continue
        bfs = plan_bfs(state, max_steps=max_steps)
        if bfs.status == "solved" and bfs.path_length >= min_bfs_steps:
            seen.add(lhash)
            layouts.append((lhash, state))

    if len(layouts) < count:
        raise PlanningError(
            f"generated only {len(layouts)}/{count} long-horizon layouts "
            f"(min_steps={min_bfs_steps})"
        )
    return layouts


def evaluate_planner_on_layouts(
    planner_label: str,
    layouts: list[tuple[str, np.ndarray]],
    plan_fn: Callable[[np.ndarray], PlanResult],
    *,
    optimal_lengths: list[int] | None = None,
    max_steps: int = 24,
    seeds: Sequence[int] = (1337, 2027, 31415),
    iterations: int = 1000,
    expect_simulation: bool = False,
) -> dict[str, Any]:
    """Run a planner across unique layouts and audit every plan in exact GridWorldEnv."""
    if not layouts:
        raise PlanningError("cannot evaluate planner on empty layout list")

    real_success_flags: list[int] = []
    selective_success_flags: list[int] = []
    acted_success_flags: list[int] = []
    model_induced_flags: list[int] = []
    hazard_flags: list[int] = []
    agreement_flags: list[int] = []
    optimality_ratios: list[float] = []
    expansions_list: list[int] = []
    elapsed_ms_list: list[float] = []
    provenance_flags: list[int] = []
    unverified_flags: list[int] = []
    abstained = 0
    solved_predicted = 0
    peak_memory_bytes = 0
    checkpoint_sha256: str | None = None

    for idx, (_, s0) in enumerate(layouts):
        plan = plan_fn(s0)
        if checkpoint_sha256 is None and plan.checkpoint_sha256 is not None:
            checkpoint_sha256 = plan.checkpoint_sha256

        expansions_list.append(int(plan.node_expansions))
        elapsed_ms_list.append(float(plan.elapsed_ms))
        peak_memory_bytes = max(
            peak_memory_bytes, int(plan.metadata.get("peak_memory_bytes", 0))
        )

        if expect_simulation:
            prov_ok = (
                plan.provenance == SIMULATION_PROVENANCE
                and plan.source_type == SIMULATION_SOURCE_TYPE
            )
            provenance_flags.append(int(prov_ok))
            unverified_flags.append(int(plan.verified is False))
        else:
            provenance_flags.append(int(plan.provenance == EXACT_PROVENANCE))
            unverified_flags.append(0)

        if plan.predicted_goal:
            solved_predicted += 1

        if plan.status == "abstain":
            abstained += 1
            real_goal = False
            real_hazard = False
            exec_steps = 0
        else:
            exec_res = execute_plan_in_env(s0, plan.actions, max_steps=max_steps)
            real_goal = bool(exec_res["goal_reached"])
            real_hazard = bool(exec_res["hazard_hit"])
            exec_steps = int(exec_res["steps_executed"])
            selective_success_flags.append(int(real_goal))
            if plan.predicted_goal:
                acted_success_flags.append(int(real_goal))
            agreement_flags.append(int(plan.predicted_goal == real_goal))

        real_success_flags.append(int(real_goal))
        hazard_flags.append(int(real_hazard))
        model_induced_flags.append(int(plan.predicted_goal and not real_goal))

        if real_goal and optimal_lengths is not None:
            opt_len = int(optimal_lengths[idx])
            if opt_len > 0:
                optimality_ratios.append(exec_steps / opt_len)
            elif exec_steps == 0:
                optimality_ratios.append(1.0)

    n = len(layouts)
    success_arr = np.asarray(real_success_flags, dtype=np.int64)
    ci_lo, ci_hi = bootstrap_ci(success_arr, seeds=seeds, iterations=iterations)
    non_abstained = n - abstained

    summary: dict[str, Any] = {
        "planner": planner_label,
        "layouts_total": n,
        "solved_predicted": solved_predicted,
        "abstained": abstained,
        "coverage": float(non_abstained / n),
        "abstention_rate": float(abstained / n),
        "real_goal_success_rate": float(success_arr.mean()),
        "real_goal_success_95ci": [ci_lo, ci_hi],
        "selective_goal_success_rate": (
            float(np.mean(selective_success_flags)) if selective_success_flags else 0.0
        ),
        "acted_goal_precision": (
            float(np.mean(acted_success_flags)) if acted_success_flags else 0.0
        ),
        "path_optimality_ratio": (
            float(np.mean(optimality_ratios)) if optimality_ratios else None
        ),
        "model_induced_failures": int(sum(model_induced_flags)),
        "model_induced_failure_rate": float(np.mean(model_induced_flags)),
        "hazard_collisions": int(sum(hazard_flags)),
        "hazard_collision_rate": float(np.mean(hazard_flags)),
        "predicted_vs_executed_agreement_rate": (
            float(np.mean(agreement_flags)) if agreement_flags else 0.0
        ),
        "mean_node_expansions": float(np.mean(expansions_list)),
        "median_elapsed_ms": float(statistics.median(elapsed_ms_list)),
        "p95_elapsed_ms": float(_percentile(elapsed_ms_list, 0.95)),
        "peak_memory_bytes": int(peak_memory_bytes),
        "provenance_rate": float(np.mean(provenance_flags)),
        "checkpoint_sha256": checkpoint_sha256,
        "_real_success_flags": success_arr,
    }
    if expect_simulation:
        summary["simulation_provenance_rate"] = float(np.mean(provenance_flags))
        summary["unverified_rate"] = float(np.mean(unverified_flags))
    return summary


def _strip_internal(entry: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in entry.items() if not k.startswith("_")}


def _load_simulator_checked(
    artifact_dir: Path, expected_manifest_sha: str
) -> Any:
    from hai.world.simulator import WorldModelSimulator

    sim = WorldModelSimulator.load(artifact_dir)
    if sim.dataset_manifest_sha256 and sim.dataset_manifest_sha256 != expected_manifest_sha:
        raise PlanningError(
            f"checkpoint in {artifact_dir} manifest SHA-256 mismatch with gridworld-v1"
        )
    return sim


def _jepa_uncertainty_deltas(
    jepa_tau: dict[str, Any], jepa_blind: dict[str, Any], *, tau: float
) -> dict[str, Any]:
    sel_delta = float(
        jepa_tau["selective_goal_success_rate"] - jepa_blind["selective_goal_success_rate"]
    )
    prec_delta = float(
        jepa_tau["acted_goal_precision"] - jepa_blind["acted_goal_precision"]
    )
    fail_delta = float(
        jepa_tau["model_induced_failure_rate"] - jepa_blind["model_induced_failure_rate"]
    )
    haz_delta = float(
        jepa_tau["hazard_collision_rate"] - jepa_blind["hazard_collision_rate"]
    )
    return {
        "tau": float(tau),
        "selective_goal_success_delta": sel_delta,
        "acted_goal_precision_delta": prec_delta,
        "model_induced_failure_delta": fail_delta,
        "hazard_collision_delta": haz_delta,
        "abstention_rate_tau": float(jepa_tau["abstention_rate"]),
        "abstention_rate_tau0": float(jepa_blind["abstention_rate"]),
        "improved": bool(
            sel_delta > 0.0 or prec_delta > 0.0 or fail_delta < 0.0 or haz_delta < 0.0
        ),
    }


def _check_planning_gates(
    planners_internal: dict[str, dict[str, Any]],
    *,
    stress_planners: dict[str, dict[str, Any]] | None,
    counterfactual_report: dict[str, Any] | None,
    seeds: Sequence[int],
    iterations: int,
    tau: float,
) -> dict[str, Any]:
    gates: dict[str, Any] = {}
    paired_comparisons: dict[str, Any] = {}

    bfs = planners_internal.get("bfs")
    astar = planners_internal.get("astar")
    if bfs is not None and astar is not None:
        gate1 = (
            float(bfs["real_goal_success_rate"]) == 1.0
            and float(astar["real_goal_success_rate"]) == 1.0
            and astar["path_optimality_ratio"] is not None
            and abs(float(astar["path_optimality_ratio"]) - 1.0) < 1e-9
            and float(astar["mean_node_expansions"]) < float(bfs["mean_node_expansions"])
        )
        gates["gate_1_exact_baselines"] = bool(gate1)

    wm_tau = planners_internal.get("world-model-v1")
    rw = planners_internal.get("random-walk")
    if wm_tau is not None and rw is not None:
        ci_lo, ci_hi = paired_bootstrap_delta_ci(
            wm_tau["_real_success_flags"],
            rw["_real_success_flags"],
            seeds=seeds,
            iterations=iterations,
        )
        paired_comparisons["world_model_vs_random_walk"] = {
            "delta_real_goal_success_rate": float(
                wm_tau["real_goal_success_rate"] - rw["real_goal_success_rate"]
            ),
            "paired_95ci": [ci_lo, ci_hi],
        }
        opt = wm_tau["path_optimality_ratio"]
        gate2 = (
            float(wm_tau["real_goal_success_rate"]) >= 0.90
            and ci_lo > 0.0
            and opt is not None
            and float(opt) <= 1.15
            and float(wm_tau["model_induced_failure_rate"]) < 0.05
            and float(wm_tau["simulation_provenance_rate"]) == 1.0
            and float(wm_tau["unverified_rate"]) == 1.0
        )
        gates["gate_2_world_model_planning"] = bool(gate2)

    jepa_tau = planners_internal.get("world-jepa-v1")
    jepa_blind = planners_internal.get("world-jepa-v1-tau0")
    if jepa_tau is not None and jepa_blind is not None and tau > 0.0:
        std_deltas = _jepa_uncertainty_deltas(jepa_tau, jepa_blind, tau=tau)
        paired_comparisons["world_jepa_tau_vs_tau0"] = std_deltas

        stress_improved = False
        if stress_planners is not None:
            s_jepa_tau = stress_planners.get("world-jepa-v1")
            s_jepa_blind = stress_planners.get("world-jepa-v1-tau0")
            if s_jepa_tau is not None and s_jepa_blind is not None:
                stress_deltas = _jepa_uncertainty_deltas(s_jepa_tau, s_jepa_blind, tau=tau)
                paired_comparisons["world_jepa_stress_tau_vs_tau0"] = stress_deltas
                stress_improved = bool(
                    stress_deltas["improved"]
                    and float(s_jepa_tau["simulation_provenance_rate"]) == 1.0
                    and float(s_jepa_tau["unverified_rate"]) == 1.0
                )

        gate3 = (
            float(jepa_tau["simulation_provenance_rate"]) == 1.0
            and float(jepa_tau["unverified_rate"]) == 1.0
            and (std_deltas["improved"] or stress_improved)
        )
        gates["gate_3_uncertainty_respect"] = bool(gate3)

    if counterfactual_report is not None:
        cf_models = counterfactual_report.get("models", {})
        cf_primary = cf_models.get("world-model-v1")
        if cf_primary is not None:
            gate4 = (
                float(cf_primary["ranking_accuracy"]) >= 0.90
                and float(cf_primary["paired_95ci_vs_random"][0]) > 0.0
                and float(cf_primary["simulation_provenance_rate"]) == 1.0
                and float(cf_primary["unverified_rate"]) == 1.0
            )
            gates["gate_4_counterfactual_and_provenance"] = bool(gate4)

    if gates:
        gates["all_evaluated_gates_passed"] = bool(all(gates.values()))
    return {"gates": gates, "paired_comparisons": paired_comparisons}


def evaluate_planning(
    config_path: Path,
    root: Path,
    *,
    planner: str = "all",
    environment: str = "gridworld",
    split: str = "validation",
    model_dir: Path | None = None,
    jepa_dir: Path | None = None,
    require_real_checkpoints: bool = False,
    beam_width: int | None = None,
    min_plan_confidence: float | None = None,
    include_counterfactual: bool = False,
) -> dict[str, Any]:
    """Evaluate exact baselines and/or batched uncertainty-aware world-model planners."""
    if environment != "gridworld":
        raise PlanningError(f"unsupported environment {environment!r}; expected 'gridworld'")
    if planner not in {"bfs", "astar", "random-walk", "world-model-search", "all"}:
        raise PlanningError(f"unknown planner: {planner!r}")

    cfg = load_planning_config(config_path)
    dataset_dir = _resolve_repo_path(root, cfg.get("dataset_dir", "data/world/gridworld-v1"))
    data_info = load_unique_gridworld_layouts(dataset_dir, split)
    layouts: list[tuple[str, np.ndarray]] = data_info["layouts"]

    max_steps = int(cfg.get("max_steps", 24))
    max_expansions = int(cfg.get("max_expansions", 6000))
    used_beam = int(beam_width if beam_width is not None else cfg.get("beam_width", 12))
    used_tau = float(
        min_plan_confidence
        if min_plan_confidence is not None
        else cfg.get("min_plan_confidence", 0.70)
    )
    risk_penalty = float(cfg.get("risk_penalty", 0.0))
    verify_goal_rollout = bool(cfg.get("verify_goal_rollout", True))
    rw_seed = int(cfg.get("random_walk_seed", 1337))
    seeds = [int(s) for s in cfg.get("bootstrap_seeds", [1337, 2027, 31415])]
    iterations = int(cfg.get("bootstrap_iterations", 1000))

    bfs_lengths = [
        plan_bfs(s0, max_steps=max_steps, max_expansions=max_expansions).path_length
        for _, s0 in layouts
    ]

    planners_internal: dict[str, dict[str, Any]] = {}

    if planner in {"bfs", "all"}:
        planners_internal["bfs"] = evaluate_planner_on_layouts(
            "bfs",
            layouts,
            lambda s: plan_bfs(s, max_steps=max_steps, max_expansions=max_expansions),
            optimal_lengths=bfs_lengths,
            max_steps=max_steps,
            seeds=seeds,
            iterations=iterations,
            expect_simulation=False,
        )

    if planner in {"astar", "all"}:
        planners_internal["astar"] = evaluate_planner_on_layouts(
            "astar",
            layouts,
            lambda s: plan_astar(s, max_steps=max_steps, max_expansions=max_expansions),
            optimal_lengths=bfs_lengths,
            max_steps=max_steps,
            seeds=seeds,
            iterations=iterations,
            expect_simulation=False,
        )

    if planner in {"random-walk", "all"}:
        planners_internal["random-walk"] = evaluate_planner_on_layouts(
            "random-walk",
            layouts,
            lambda s, _idx=[0]: (
                _idx.__setitem__(0, _idx[0] + 1)
                or plan_random_walk(s, max_steps=max_steps, seed=rw_seed + _idx[0] - 1)
            ),
            optimal_lengths=bfs_lengths,
            max_steps=max_steps,
            seeds=seeds,
            iterations=iterations,
            expect_simulation=False,
        )

    simulators_loaded: dict[str, Any] = {}
    if planner in {"world-model-search", "all"}:
        primary_default = cfg.get("world_model_dir", "artifacts/world/world-model-v1")
        primary_dir = _resolve_repo_path(
            root, model_dir if model_dir is not None else primary_default
        )
        ctrl_default = cfg.get("jepa_model_dir", "artifacts/world/world-jepa-v1")
        ctrl_dir = _resolve_repo_path(
            root, jepa_dir if jepa_dir is not None else ctrl_default
        )

        primary_ckpt = primary_dir / "checkpoint.pt"
        if primary_ckpt.is_file():
            simulators_loaded["world-model-v1"] = _load_simulator_checked(
                primary_dir, data_info["manifest_sha256"]
            )
        elif require_real_checkpoints:
            raise PlanningError(
                f"require_real_checkpoints=True missing world-model-v1 checkpoint: {primary_ckpt}"
            )

        ctrl_ckpt = ctrl_dir / "checkpoint.pt"
        if ctrl_ckpt.is_file():
            simulators_loaded["world-jepa-v1"] = _load_simulator_checked(
                ctrl_dir, data_info["manifest_sha256"]
            )
        elif require_real_checkpoints and planner == "all":
            raise PlanningError(
                f"require_real_checkpoints=True missing world-jepa-v1 checkpoint: {ctrl_ckpt}"
            )

        for sim_name, sim_obj in simulators_loaded.items():
            planners_internal[sim_name] = evaluate_planner_on_layouts(
                f"world-model-search:{sim_name}:tau={used_tau:.2f}",
                layouts,
                lambda s, _sim=sim_obj: plan_world_model_search(
                    s,
                    _sim,
                    beam_width=used_beam,
                    max_steps=max_steps,
                    min_plan_confidence=used_tau,
                    risk_penalty=risk_penalty,
                    max_expansions=max_expansions,
                    verify_goal_rollout=verify_goal_rollout,
                ),
                optimal_lengths=bfs_lengths,
                max_steps=max_steps,
                seeds=seeds,
                iterations=iterations,
                expect_simulation=True,
            )
            planners_internal[f"{sim_name}-tau0"] = evaluate_planner_on_layouts(
                f"world-model-search:{sim_name}:tau=0.00",
                layouts,
                lambda s, _sim=sim_obj: plan_world_model_search(
                    s,
                    _sim,
                    beam_width=used_beam,
                    max_steps=max_steps,
                    min_plan_confidence=0.0,
                    risk_penalty=0.0,
                    max_expansions=max_expansions,
                    verify_goal_rollout=False,
                ),
                optimal_lengths=bfs_lengths,
                max_steps=max_steps,
                seeds=seeds,
                iterations=iterations,
                expect_simulation=True,
            )

    stress_report: dict[str, Any] | None = None
    stress_planners_internal: dict[str, dict[str, Any]] | None = None
    stress_count = int(
        cfg.get("stress_test_layouts_val", 0)
        if split == "validation"
        else cfg.get("stress_test_layouts_test", 0)
    )
    if (
        planner in {"world-model-search", "all"}
        and "world-jepa-v1" in simulators_loaded
        and stress_count > 0
    ):
        stress_min_steps = int(cfg.get("stress_min_bfs_steps", 10))
        stress_seed = int(
            cfg.get("stress_seed_val", 10001)
            if split == "validation"
            else cfg.get("stress_seed_test", 20002)
        )
        stress_layouts = generate_long_horizon_stress_layouts(
            count=stress_count,
            min_bfs_steps=stress_min_steps,
            max_steps=max_steps,
            seed=stress_seed,
            exclude_hashes=data_info["all_known_hashes"],
        )
        stress_bfs_lengths = [
            plan_bfs(s0, max_steps=max_steps, max_expansions=max_expansions).path_length
            for _, s0 in stress_layouts
        ]
        stress_planners_internal = {
            "bfs": evaluate_planner_on_layouts(
                "bfs",
                stress_layouts,
                lambda s: plan_bfs(s, max_steps=max_steps, max_expansions=max_expansions),
                optimal_lengths=stress_bfs_lengths,
                max_steps=max_steps,
                seeds=seeds,
                iterations=iterations,
                expect_simulation=False,
            ),
            "astar": evaluate_planner_on_layouts(
                "astar",
                stress_layouts,
                lambda s: plan_astar(s, max_steps=max_steps, max_expansions=max_expansions),
                optimal_lengths=stress_bfs_lengths,
                max_steps=max_steps,
                seeds=seeds,
                iterations=iterations,
                expect_simulation=False,
            ),
        }
        for sim_name, sim_obj in simulators_loaded.items():
            stress_planners_internal[sim_name] = evaluate_planner_on_layouts(
                f"world-model-search:{sim_name}:tau={used_tau:.2f}",
                stress_layouts,
                lambda s, _sim=sim_obj: plan_world_model_search(
                    s,
                    _sim,
                    beam_width=used_beam,
                    max_steps=max_steps,
                    min_plan_confidence=used_tau,
                    risk_penalty=risk_penalty,
                    max_expansions=max_expansions,
                    verify_goal_rollout=verify_goal_rollout,
                ),
                optimal_lengths=stress_bfs_lengths,
                max_steps=max_steps,
                seeds=seeds,
                iterations=iterations,
                expect_simulation=True,
            )
            stress_planners_internal[f"{sim_name}-tau0"] = evaluate_planner_on_layouts(
                f"world-model-search:{sim_name}:tau=0.00",
                stress_layouts,
                lambda s, _sim=sim_obj: plan_world_model_search(
                    s,
                    _sim,
                    beam_width=used_beam,
                    max_steps=max_steps,
                    min_plan_confidence=0.0,
                    risk_penalty=0.0,
                    max_expansions=max_expansions,
                    verify_goal_rollout=False,
                ),
                optimal_lengths=stress_bfs_lengths,
                max_steps=max_steps,
                seeds=seeds,
                iterations=iterations,
                expect_simulation=True,
            )
        stress_report = {
            "layouts_evaluated": len(stress_layouts),
            "min_bfs_steps": stress_min_steps,
            "seed": stress_seed,
            "source_overlap_with_gridworld": False,
            "planners": {
                name: _strip_internal(val) for name, val in stress_planners_internal.items()
            },
        }

    counterfactual_report: dict[str, Any] | None = None
    if include_counterfactual and simulators_loaded:
        counterfactual_report = evaluate_counterfactual_benchmark(
            layouts,
            simulators_loaded,
            seeds=seeds,
            iterations=iterations,
            max_steps=max_steps,
            eval_seed=rw_seed,
        )

    gate_bundle = _check_planning_gates(
        planners_internal,
        stress_planners=stress_planners_internal,
        counterfactual_report=counterfactual_report,
        seeds=seeds,
        iterations=iterations,
        tau=used_tau,
    )

    out_dir = _resolve_repo_path(root, cfg.get("output_dir", "artifacts/planning"))
    out_dir.mkdir(parents=True, exist_ok=True)
    report_name = (
        f"plan-eval-{split}.json" if planner == "all" else f"plan-eval-{planner}-{split}.json"
    )
    report_path = out_dir / report_name

    report: dict[str, Any] = {
        "schema_version": 1,
        "config_id": str(cfg.get("id", "gridworld-plan-v1")),
        "environment": environment,
        "planner": planner,
        "split": split,
        "evaluated_partition": data_info["evaluated_partition"],
        "dataset_id": data_info["dataset_id"],
        "dataset_manifest_sha256": data_info["manifest_sha256"],
        "eval_split_sha256": data_info["eval_split_sha256"],
        "source_overlap_with_train": data_info["source_overlap_with_train"],
        "layouts_evaluated": len(layouts),
        "hyperparameters": {
            "beam_width": used_beam,
            "min_plan_confidence": used_tau,
            "max_steps": max_steps,
            "max_expansions": max_expansions,
            "risk_penalty": risk_penalty,
            "verify_goal_rollout": verify_goal_rollout,
            "bootstrap_seeds": seeds,
            "bootstrap_iterations": iterations,
        },
        "planners": {name: _strip_internal(val) for name, val in planners_internal.items()},
        "paired_comparisons": gate_bundle["paired_comparisons"],
        "gates": gate_bundle["gates"],
    }
    if counterfactual_report is not None:
        report["counterfactual"] = counterfactual_report
    if stress_report is not None:
        report["stress_test"] = stress_report

    report_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    report["report_path"] = str(report_path)
    report["report_sha256"] = write_sha256_sidecar(report_path)
    return report


def evaluate_counterfactual(
    config_path: Path,
    root: Path,
    *,
    split: str = "validation",
    model_dir: Path | None = None,
    jepa_dir: Path | None = None,
    require_real_checkpoints: bool = False,
) -> dict[str, Any]:
    """Run counterfactual action and state-intervention benchmark on validation or frozen test."""
    cfg = load_planning_config(config_path)
    dataset_dir = _resolve_repo_path(root, cfg.get("dataset_dir", "data/world/gridworld-v1"))
    data_info = load_unique_gridworld_layouts(dataset_dir, split)
    layouts: list[tuple[str, np.ndarray]] = data_info["layouts"]

    max_steps = int(cfg.get("max_steps", 24))
    rw_seed = int(cfg.get("random_walk_seed", 1337))
    seeds = [int(s) for s in cfg.get("bootstrap_seeds", [1337, 2027, 31415])]
    iterations = int(cfg.get("bootstrap_iterations", 1000))

    primary_dir = (
        _resolve_repo_path(root, model_dir)
        if model_dir is not None
        else _resolve_repo_path(root, cfg.get("world_model_dir", "artifacts/world/world-model-v1"))
    )
    ctrl_dir = (
        _resolve_repo_path(root, jepa_dir)
        if jepa_dir is not None
        else _resolve_repo_path(root, cfg.get("jepa_model_dir", "artifacts/world/world-jepa-v1"))
    )

    simulators: dict[str, Any] = {}
    primary_ckpt = primary_dir / "checkpoint.pt"
    if primary_ckpt.is_file():
        simulators["world-model-v1"] = _load_simulator_checked(
            primary_dir, data_info["manifest_sha256"]
        )
    elif require_real_checkpoints:
        raise PlanningError(
            f"require_real_checkpoints=True missing world-model-v1 checkpoint: {primary_ckpt}"
        )

    ctrl_ckpt = ctrl_dir / "checkpoint.pt"
    if ctrl_ckpt.is_file():
        simulators["world-jepa-v1"] = _load_simulator_checked(
            ctrl_dir, data_info["manifest_sha256"]
        )

    cf = evaluate_counterfactual_benchmark(
        layouts,
        simulators,
        seeds=seeds,
        iterations=iterations,
        max_steps=max_steps,
        eval_seed=rw_seed,
    )
    cf_models = cf.get("models", {})
    primary_cf = cf_models.get("world-model-v1")
    gate_passed = bool(
        primary_cf is not None
        and float(primary_cf["ranking_accuracy"]) >= 0.90
        and float(primary_cf["paired_95ci_vs_random"][0]) > 0.0
        and float(primary_cf["simulation_provenance_rate"]) == 1.0
        and float(primary_cf["unverified_rate"]) == 1.0
    )

    out_dir = _resolve_repo_path(root, cfg.get("output_dir", "artifacts/planning"))
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / f"counterfactual-eval-{split}.json"

    report: dict[str, Any] = {
        "schema_version": 1,
        "config_id": str(cfg.get("id", "gridworld-plan-v1")),
        "split": split,
        "evaluated_partition": data_info["evaluated_partition"],
        "dataset_id": data_info["dataset_id"],
        "dataset_manifest_sha256": data_info["manifest_sha256"],
        "eval_split_sha256": data_info["eval_split_sha256"],
        "source_overlap_with_train": data_info["source_overlap_with_train"],
        "layouts_evaluated": len(layouts),
        **cf,
        "gates": {"gate_4_counterfactual_and_provenance": gate_passed},
    }
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    report["report_path"] = str(report_path)
    report["report_sha256"] = write_sha256_sidecar(report_path)
    return report
