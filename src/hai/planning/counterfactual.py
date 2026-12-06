from __future__ import annotations

import random
import statistics
import time
from collections import deque
from collections.abc import Sequence
from typing import Any

import numpy as np

from hai.planning.search import (
    MOVE_ACTIONS,
    SIMULATION_PROVENANCE,
    SIMULATION_SOURCE_TYPE,
    PlanningError,
    compact_state_key,
    execute_plan_in_env,
    plan_bfs,
)
from hai.world.gridworld import (
    AGENT,
    BOX,
    GOAL,
    HAZARD,
    KEY,
    LOCKED_DOOR,
    WALL,
    layout_hash,
    resolve_action,
    step_state,
    validate_state_invariants,
)
from hai.world.rollouts import CopyStateBaseline, bootstrap_ci, paired_bootstrap_delta_ci


def _enforce_sim_bundle(bundle: dict[str, Any]) -> None:
    if bundle.get("provenance") != SIMULATION_PROVENANCE:
        raise PlanningError(
            f"counterfactual rollout must carry provenance={SIMULATION_PROVENANCE!r}"
        )
    if bundle.get("source_type") != SIMULATION_SOURCE_TYPE:
        raise PlanningError(
            f"counterfactual rollout must carry source_type={SIMULATION_SOURCE_TYPE!r}"
        )


def rank_branch_outcomes(
    branch_a: dict[str, Any],
    branch_b: dict[str, Any],
    *,
    reward_tie_tol: float = 0.05,
) -> str:
    """Deterministically rank two rollout branches by goal achievement, safety, and reward."""

    def _tier(b: dict[str, Any]) -> int:
        if bool(b["goal_reached"]) and not bool(b["hazard_hit"]):
            return 2
        if not bool(b["hazard_hit"]):
            return 1
        return 0

    ta, tb = _tier(branch_a), _tier(branch_b)
    if ta != tb:
        return "A" if ta > tb else "B"
    delta_r = float(branch_a["total_reward"]) - float(branch_b["total_reward"])
    if abs(delta_r) > reward_tie_tol:
        return "A" if delta_r > 0.0 else "B"
    return "tie"


def _summarize_predicted_branch(
    actions: list[int],
    states: np.ndarray,
    rewards: np.ndarray,
    dones: np.ndarray,
    raw_confs: np.ndarray,
    cal_confs: np.ndarray,
    *,
    model_version: str,
    checkpoint_sha256: str | None,
) -> dict[str, Any]:
    horizon = len(actions)
    goal_reached = False
    hazard_hit = False
    terminal_idx = horizon - 1
    total_reward = 0.0
    invariants_valid = True

    for step_idx in range(horizon):
        s_step = states[step_idx]
        ok_step, _ = validate_state_invariants(s_step)
        if not ok_step:
            invariants_valid = False
        r_step = float(rewards[step_idx])
        d_step = bool(dones[step_idx])
        total_reward += r_step

        goal_here = bool(np.any((s_step[AGENT] & s_step[GOAL]) != 0))
        hazard_here = bool(np.any((s_step[AGENT] & s_step[HAZARD]) != 0)) or (
            d_step and not goal_here and r_step < -0.5
        )
        if hazard_here:
            hazard_hit = True
            terminal_idx = step_idx
            break
        if goal_here:
            goal_reached = True
            terminal_idx = step_idx
            break
        if d_step:
            terminal_idx = step_idx
            break

    final_state = np.asarray(states[terminal_idx], dtype=np.uint8)
    raw_c = float(np.clip(raw_confs[terminal_idx], 0.0, 1.0))
    cal_c = float(np.clip(cal_confs[terminal_idx], 0.0, 1.0))
    return {
        "actions": list(actions),
        "horizon": int(horizon),
        "terminal_step": int(terminal_idx + 1),
        "goal_reached": bool(goal_reached),
        "hazard_hit": bool(hazard_hit),
        "total_reward": float(total_reward),
        "invariants_valid": bool(invariants_valid),
        "raw_confidence": raw_c,
        "calibrated_confidence": cal_c,
        "final_state": final_state,
        "final_state_hash": layout_hash(final_state),
        "model_version": model_version,
        "checkpoint_sha256": checkpoint_sha256,
        "provenance": SIMULATION_PROVENANCE,
        "source_type": SIMULATION_SOURCE_TYPE,
        "verified": False,
    }


def compare_counterfactual_actions(
    state: np.ndarray,
    action_seq_a: Sequence[int | str],
    action_seq_b: Sequence[int | str],
    simulator: Any,
) -> dict[str, Any]:
    """Compare two candidate action sequences from the same starting GridWorld state."""
    s0 = np.asarray(state, dtype=np.uint8)
    ok, errs = validate_state_invariants(s0)
    if not ok:
        raise PlanningError(f"invalid counterfactual starting state: {errs}")
    acts_a = [resolve_action(a) for a in action_seq_a]
    acts_b = [resolve_action(a) for a in action_seq_b]
    if not acts_a or not acts_b:
        raise PlanningError("action_seq_a and action_seq_b must be non-empty")

    max_len = max(len(acts_a), len(acts_b))
    pad_a = acts_a + [0] * (max_len - len(acts_a))
    pad_b = acts_b + [0] * (max_len - len(acts_b))
    batch_states = np.stack([s0, s0], axis=0)
    batch_actions = np.asarray([pad_a, pad_b], dtype=np.uint8)

    out = simulator.rollout_batch(batch_states, batch_actions)
    _enforce_sim_bundle(out)
    default_ver = getattr(simulator, "model_version", "world-model")
    model_version = str(out.get("model_version", default_ver))
    ckpt_sha = out.get("checkpoint_sha256", getattr(simulator, "checkpoint_sha256", None))

    states_arr = np.asarray(out["states"], dtype=np.uint8)
    rewards_arr = np.asarray(out["rewards"], dtype=np.float32)
    dones_arr = np.asarray(out["dones"], dtype=np.uint8)
    raw_arr = np.asarray(out["raw_confidences"], dtype=np.float64)
    cal_arr = np.asarray(out.get("calibrated_confidences", raw_arr), dtype=np.float64)

    outcome_a = _summarize_predicted_branch(
        acts_a,
        states_arr[0, : len(acts_a)],
        rewards_arr[0, : len(acts_a)],
        dones_arr[0, : len(acts_a)],
        raw_arr[0, : len(acts_a)],
        cal_arr[0, : len(acts_a)],
        model_version=model_version,
        checkpoint_sha256=ckpt_sha,
    )
    outcome_b = _summarize_predicted_branch(
        acts_b,
        states_arr[1, : len(acts_b)],
        rewards_arr[1, : len(acts_b)],
        dones_arr[1, : len(acts_b)],
        raw_arr[1, : len(acts_b)],
        cal_arr[1, : len(acts_b)],
        model_version=model_version,
        checkpoint_sha256=ckpt_sha,
    )
    preferred = rank_branch_outcomes(outcome_a, outcome_b)
    return {
        "comparison_type": "action_counterfactual",
        "outcome_a": outcome_a,
        "outcome_b": outcome_b,
        "predicted_reward_delta": float(outcome_a["total_reward"] - outcome_b["total_reward"]),
        "predicted_terminal_delta": {
            "goal_delta": int(outcome_a["goal_reached"]) - int(outcome_b["goal_reached"]),
            "hazard_delta": int(outcome_a["hazard_hit"]) - int(outcome_b["hazard_hit"]),
        },
        "min_branch_confidence": float(
            min(outcome_a["calibrated_confidence"], outcome_b["calibrated_confidence"])
        ),
        "preferred_branch": preferred,
        "model_version": model_version,
        "checkpoint_sha256": ckpt_sha,
        "provenance": SIMULATION_PROVENANCE,
        "source_type": SIMULATION_SOURCE_TYPE,
        "verified": False,
    }


def compare_counterfactual_intervention(
    state: np.ndarray,
    modified_state: np.ndarray,
    action_seq: Sequence[int | str],
    simulator: Any,
) -> dict[str, Any]:
    """Compare running identical actions under factual state vs intervened modified_state."""
    s_a = np.asarray(state, dtype=np.uint8)
    s_b = np.asarray(modified_state, dtype=np.uint8)
    ok_a, errs_a = validate_state_invariants(s_a)
    if not ok_a:
        raise PlanningError(f"invalid factual state: {errs_a}")
    ok_b, errs_b = validate_state_invariants(s_b)
    if not ok_b:
        raise PlanningError(f"invalid modified_state: {errs_b}")
    acts = [resolve_action(a) for a in action_seq]
    if not acts:
        raise PlanningError("action_seq must be non-empty")

    batch_states = np.stack([s_a, s_b], axis=0)
    batch_actions = np.stack([np.asarray(acts, dtype=np.uint8)] * 2, axis=0)

    out = simulator.rollout_batch(batch_states, batch_actions)
    _enforce_sim_bundle(out)
    default_ver = getattr(simulator, "model_version", "world-model")
    model_version = str(out.get("model_version", default_ver))
    ckpt_sha = out.get("checkpoint_sha256", getattr(simulator, "checkpoint_sha256", None))

    states_arr = np.asarray(out["states"], dtype=np.uint8)
    rewards_arr = np.asarray(out["rewards"], dtype=np.float32)
    dones_arr = np.asarray(out["dones"], dtype=np.uint8)
    raw_arr = np.asarray(out["raw_confidences"], dtype=np.float64)
    cal_arr = np.asarray(out.get("calibrated_confidences", raw_arr), dtype=np.float64)

    outcome_a = _summarize_predicted_branch(
        acts,
        states_arr[0],
        rewards_arr[0],
        dones_arr[0],
        raw_arr[0],
        cal_arr[0],
        model_version=model_version,
        checkpoint_sha256=ckpt_sha,
    )
    outcome_b = _summarize_predicted_branch(
        acts,
        states_arr[1],
        rewards_arr[1],
        dones_arr[1],
        raw_arr[1],
        cal_arr[1],
        model_version=model_version,
        checkpoint_sha256=ckpt_sha,
    )
    preferred = rank_branch_outcomes(outcome_a, outcome_b)
    return {
        "comparison_type": "state_intervention",
        "outcome_a": outcome_a,
        "outcome_b": outcome_b,
        "predicted_reward_delta": float(outcome_a["total_reward"] - outcome_b["total_reward"]),
        "predicted_terminal_delta": {
            "goal_delta": int(outcome_a["goal_reached"]) - int(outcome_b["goal_reached"]),
            "hazard_delta": int(outcome_a["hazard_hit"]) - int(outcome_b["hazard_hit"]),
        },
        "min_branch_confidence": float(
            min(outcome_a["calibrated_confidence"], outcome_b["calibrated_confidence"])
        ),
        "preferred_branch": preferred,
        "model_version": model_version,
        "checkpoint_sha256": ckpt_sha,
        "provenance": SIMULATION_PROVENANCE,
        "source_type": SIMULATION_SOURCE_TYPE,
        "verified": False,
    }


def _find_hazard_path(initial_state: np.ndarray, *, max_steps: int) -> list[int] | None:
    """Find shortest exact action sequence reaching a hazard cell without hitting goal first."""
    queue: deque[tuple[np.ndarray, list[int]]] = deque([(initial_state, [])])
    visited = {compact_state_key(initial_state)}
    while queue:
        cur, path = queue.popleft()
        if len(path) >= max_steps:
            continue
        for act in MOVE_ACTIONS:
            nxt, _, done, info = step_state(cur, act)
            if info["event"] == "hazard":
                return [*path, act]
            if done:
                continue
            key = compact_state_key(nxt)
            if key not in visited:
                visited.add(key)
                queue.append((nxt, [*path, act]))
    return None


def _opposite_action(action: int) -> int:
    mapping = {1: 2, 2: 1, 3: 4, 4: 3, 0: 0}
    return mapping[action]


def _build_worse_action_sequence(
    s0: np.ndarray, opt_actions: list[int], opt_gt: dict[str, Any], *, max_steps: int
) -> tuple[list[int], dict[str, Any]]:
    candidates: list[list[int]] = []
    haz_path = _find_hazard_path(s0, max_steps=max_steps)
    if haz_path is not None:
        if len(haz_path) <= len(opt_actions):
            candidates.append(haz_path + [0] * (len(opt_actions) - len(haz_path)))
        else:
            candidates.append(haz_path)

    l_opt = len(opt_actions)
    candidates.append([_opposite_action(a) for a in opt_actions])
    candidates.append([0] * l_opt)
    if l_opt > 1:
        candidates.append(list(reversed(opt_actions)))
    for act in MOVE_ACTIONS:
        candidates.append([act] * l_opt)

    for seq in candidates:
        gt = execute_plan_in_env(s0, seq)
        if rank_branch_outcomes(opt_gt, gt) == "A":
            return seq, gt

    # Last deterministic fallback: single opposite or stay step
    fallback = [_opposite_action(opt_actions[0])]
    gt_fb = execute_plan_in_env(s0, fallback)
    return fallback, gt_fb


def _is_cell_occupied(state: np.ndarray, r: int, c: int) -> bool:
    for plane in (WALL, AGENT, KEY, LOCKED_DOOR, BOX, HAZARD, GOAL):
        if state[plane, r, c] != 0:
            return True
    return False


def _build_intervened_state(
    s0: np.ndarray, opt_actions: list[int], opt_gt: dict[str, Any]
) -> tuple[np.ndarray, dict[str, Any], str]:
    # Strategy 1: Remove key when optimal trajectory uses key/locked_door
    if "key_pickup" in opt_gt["events"] or "door_unlock" in opt_gt["events"]:
        mod = s0.copy()
        mod[KEY] = 0
        ok, _ = validate_state_invariants(mod)
        if ok:
            gt_mod = execute_plan_in_env(mod, opt_actions)
            if rank_branch_outcomes(opt_gt, gt_mod) == "A":
                return mod, gt_mod, "remove_key"

    # Trace factual trajectory cells visited by agent
    visited_cells: list[tuple[int, int]] = []
    cur = s0.copy()
    for act in opt_actions:
        cur, _, done, _ = step_state(cur, act)
        pt = np.argwhere(cur[AGENT] > 0)[0]
        visited_cells.append((int(pt[0]), int(pt[1])))
        if done:
            break

    # Strategy 2: Place a wall on an unoccupied interior cell along the optimal path
    for r, c in visited_cells[:-1]:
        if not _is_cell_occupied(s0, r, c):
            mod = s0.copy()
            mod[WALL, r, c] = 1
            ok, _ = validate_state_invariants(mod)
            if ok:
                gt_mod = execute_plan_in_env(mod, opt_actions)
                if rank_branch_outcomes(opt_gt, gt_mod) == "A":
                    return mod, gt_mod, "block_path_wall"

    # Strategy 3 (e.g. L=1 adjacent goal): relocate goal to unoccupied cell & wall old goal
    goal_pts = np.argwhere(s0[GOAL] > 0)
    grid_size = int(s0.shape[1])
    if len(goal_pts) > 0:
        gr, gc = int(goal_pts[0, 0]), int(goal_pts[0, 1])
        first_step = set(visited_cells[:1])
        for r in range(1, grid_size - 1):
            for c in range(1, grid_size - 1):
                if (r, c) in first_step or _is_cell_occupied(s0, r, c):
                    continue
                mod = s0.copy()
                mod[GOAL, gr, gc] = 0
                mod[WALL, gr, gc] = 1
                mod[GOAL, r, c] = 1
                ok, _ = validate_state_invariants(mod)
                if ok:
                    gt_mod = execute_plan_in_env(mod, opt_actions)
                    if rank_branch_outcomes(opt_gt, gt_mod) == "A":
                        return mod, gt_mod, "relocate_goal_wall"

    raise PlanningError("unable to construct valid counterfactual state intervention for layout")


def build_counterfactual_pairs(
    layouts: list[tuple[str, np.ndarray]],
    *,
    max_steps: int = 24,
) -> list[dict[str, Any]]:
    """Build balanced action and state-intervention counterfactual pairs with exact GT labels."""
    pairs: list[dict[str, Any]] = []
    for idx, (lhash, s0) in enumerate(layouts):
        bfs = plan_bfs(s0, max_steps=max_steps)
        if bfs.status != "solved" or not bfs.actions:
            raise PlanningError(f"layout {lhash} is not solvable within {max_steps} steps")
        opt_actions = bfs.actions
        opt_gt = execute_plan_in_env(s0, opt_actions)

        alt_actions, alt_gt = _build_worse_action_sequence(
            s0, opt_actions, opt_gt, max_steps=max_steps
        )
        swap = idx % 2 == 1
        if swap:
            seq_a, seq_b = alt_actions, opt_actions
            gt_a, gt_b = alt_gt, opt_gt
        else:
            seq_a, seq_b = opt_actions, alt_actions
            gt_a, gt_b = opt_gt, alt_gt
        gt_pref_act = rank_branch_outcomes(gt_a, gt_b)
        if gt_pref_act == "tie":
            raise PlanningError(f"action counterfactual pair for {lhash} tied in GridWorldEnv")

        pairs.append(
            {
                "pair_id": f"{lhash[:12]}:action",
                "layout_hash": lhash,
                "kind": "action",
                "state_a": s0,
                "state_b": s0,
                "actions_a": seq_a,
                "actions_b": seq_b,
                "gt_a": gt_a,
                "gt_b": gt_b,
                "gt_preferred": gt_pref_act,
                "gt_reward_delta": float(gt_a["total_reward"] - gt_b["total_reward"]),
                "gt_goal_delta": int(gt_a["goal_reached"]) - int(gt_b["goal_reached"]),
                "gt_hazard_delta": int(gt_a["hazard_hit"]) - int(gt_b["hazard_hit"]),
                "intervention_kind": "action_sequence",
            }
        )

        mod_state, mod_gt, int_kind = _build_intervened_state(s0, opt_actions, opt_gt)
        if swap:
            st_a, st_b = mod_state, s0
            igt_a, igt_b = mod_gt, opt_gt
        else:
            st_a, st_b = s0, mod_state
            igt_a, igt_b = opt_gt, mod_gt
        gt_pref_int = rank_branch_outcomes(igt_a, igt_b)
        if gt_pref_int == "tie":
            raise PlanningError(
                f"intervention counterfactual pair for {lhash} tied in GridWorldEnv"
            )

        pairs.append(
            {
                "pair_id": f"{lhash[:12]}:intervention",
                "layout_hash": lhash,
                "kind": "intervention",
                "state_a": st_a,
                "state_b": st_b,
                "actions_a": opt_actions,
                "actions_b": opt_actions,
                "gt_a": igt_a,
                "gt_b": igt_b,
                "gt_preferred": gt_pref_int,
                "gt_reward_delta": float(igt_a["total_reward"] - igt_b["total_reward"]),
                "gt_goal_delta": int(igt_a["goal_reached"]) - int(igt_b["goal_reached"]),
                "gt_hazard_delta": int(igt_a["hazard_hit"]) - int(igt_b["hazard_hit"]),
                "intervention_kind": int_kind,
            }
        )

    return pairs


class _CopyStateSimulatorAdapter:
    """Protocol adapter exposing P26 CopyStateBaseline for counterfactual baseline evaluation."""

    model_version = "copy-state"
    checkpoint_sha256 = "baseline-copy-state"

    def __init__(self) -> None:
        self._baseline = CopyStateBaseline()

    def rollout_batch(
        self, initial_states: np.ndarray, actions: np.ndarray, *, batch_size: int = 256
    ) -> dict[str, Any]:
        del batch_size
        return self._baseline.predict_rollouts(initial_states, actions)


def _evaluate_simulator_on_pairs(
    pairs: list[dict[str, Any]],
    simulator: Any,
    *,
    seeds: Sequence[int] = (1337, 2027, 31415),
    iterations: int = 1000,
) -> tuple[dict[str, Any], np.ndarray]:
    if not pairs:
        raise PlanningError("counterfactual pair list must be non-empty")

    correct_flags: list[int] = []
    action_flags: list[int] = []
    intervention_flags: list[int] = []
    reward_errors: list[float] = []
    terminal_matches: list[int] = []
    provenance_ok: list[int] = []
    unverified_ok: list[int] = []
    latencies_ms: list[float] = []

    for pair in pairs:
        t0 = time.perf_counter()
        if pair["kind"] == "action":
            res = compare_counterfactual_actions(
                pair["state_a"], pair["actions_a"], pair["actions_b"], simulator
            )
        else:
            res = compare_counterfactual_intervention(
                pair["state_a"], pair["state_b"], pair["actions_a"], simulator
            )
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        is_correct = int(res["preferred_branch"] == pair["gt_preferred"])
        correct_flags.append(is_correct)
        if pair["kind"] == "action":
            action_flags.append(is_correct)
        else:
            intervention_flags.append(is_correct)

        reward_errors.append(abs(float(res["predicted_reward_delta"]) - pair["gt_reward_delta"]))
        td = res["predicted_terminal_delta"]
        term_ok = int(
            int(td["goal_delta"]) == pair["gt_goal_delta"]
            and int(td["hazard_delta"]) == pair["gt_hazard_delta"]
        )
        terminal_matches.append(term_ok)

        prov_valid = (
            res["provenance"] == SIMULATION_PROVENANCE
            and res["source_type"] == SIMULATION_SOURCE_TYPE
            and res["outcome_a"]["provenance"] == SIMULATION_PROVENANCE
            and res["outcome_b"]["provenance"] == SIMULATION_PROVENANCE
        )
        unver_valid = (
            res["verified"] is False
            and res["outcome_a"]["verified"] is False
            and res["outcome_b"]["verified"] is False
        )
        provenance_ok.append(int(prov_valid))
        unverified_ok.append(int(unver_valid))

    flags_arr = np.asarray(correct_flags, dtype=np.int64)
    ci_low, ci_high = bootstrap_ci(flags_arr, seeds=seeds, iterations=iterations)
    ordered_lat = sorted(latencies_ms)
    p95_idx = min(len(ordered_lat) - 1, int(0.95 * (len(ordered_lat) - 1)))

    metrics = {
        "model_version": str(getattr(simulator, "model_version", "unknown")),
        "checkpoint_sha256": getattr(simulator, "checkpoint_sha256", None),
        "pairs_total": len(pairs),
        "action_pairs": len(action_flags),
        "intervention_pairs": len(intervention_flags),
        "ranking_accuracy": float(flags_arr.mean()),
        "ranking_accuracy_95ci": [ci_low, ci_high],
        "action_ranking_accuracy": float(np.mean(action_flags)) if action_flags else 0.0,
        "intervention_ranking_accuracy": (
            float(np.mean(intervention_flags)) if intervention_flags else 0.0
        ),
        "reward_delta_mae": float(np.mean(reward_errors)),
        "terminal_delta_accuracy": float(np.mean(terminal_matches)),
        "simulation_provenance_rate": float(np.mean(provenance_ok)),
        "unverified_rate": float(np.mean(unverified_ok)),
        "median_pair_ms": float(statistics.median(latencies_ms)),
        "p95_pair_ms": float(ordered_lat[p95_idx]),
    }
    return metrics, flags_arr


def evaluate_counterfactual_benchmark(
    layouts: list[tuple[str, np.ndarray]],
    simulators: dict[str, Any],
    *,
    seeds: Sequence[int] = (1337, 2027, 31415),
    iterations: int = 1000,
    max_steps: int = 24,
    eval_seed: int = 1337,
) -> dict[str, Any]:
    """Evaluate counterfactual branch-ranking accuracy vs empirical random/majority/copy-state."""
    pairs = build_counterfactual_pairs(layouts, max_steps=max_steps)
    gt_labels = [p["gt_preferred"] for p in pairs]
    count_a = sum(1 for lbl in gt_labels if lbl == "A")
    count_b = sum(1 for lbl in gt_labels if lbl == "B")
    majority_label = "A" if count_a >= count_b else "B"

    rng = random.Random(int(eval_seed))
    random_flags = np.asarray(
        [int(rng.choice(("A", "B")) == lbl) for lbl in gt_labels], dtype=np.int64
    )
    majority_flags = np.asarray([int(majority_label == lbl) for lbl in gt_labels], dtype=np.int64)

    rand_ci = bootstrap_ci(random_flags, seeds=seeds, iterations=iterations)
    maj_ci = bootstrap_ci(majority_flags, seeds=seeds, iterations=iterations)

    copy_metrics, copy_flags = _evaluate_simulator_on_pairs(
        pairs, _CopyStateSimulatorAdapter(), seeds=seeds, iterations=iterations
    )

    baselines: dict[str, Any] = {
        "random": {
            "pairs_total": len(pairs),
            "ranking_accuracy": float(random_flags.mean()),
            "ranking_accuracy_95ci": [rand_ci[0], rand_ci[1]],
        },
        "majority-class": {
            "pairs_total": len(pairs),
            "majority_label": majority_label,
            "ranking_accuracy": float(majority_flags.mean()),
            "ranking_accuracy_95ci": [maj_ci[0], maj_ci[1]],
        },
        "copy-state": copy_metrics,
    }

    models_report: dict[str, Any] = {}
    for name, sim in simulators.items():
        m_metrics, m_flags = _evaluate_simulator_on_pairs(
            pairs, sim, seeds=seeds, iterations=iterations
        )
        ci_vs_rand = paired_bootstrap_delta_ci(
            m_flags, random_flags, seeds=seeds, iterations=iterations
        )
        ci_vs_copy = paired_bootstrap_delta_ci(
            m_flags, copy_flags, seeds=seeds, iterations=iterations
        )
        models_report[name] = {
            **m_metrics,
            "delta_vs_random": float(m_metrics["ranking_accuracy"] - random_flags.mean()),
            "paired_95ci_vs_random": [ci_vs_rand[0], ci_vs_rand[1]],
            "delta_vs_copy_state": float(m_metrics["ranking_accuracy"] - copy_flags.mean()),
            "paired_95ci_vs_copy_state": [ci_vs_copy[0], ci_vs_copy[1]],
        }

    return {
        "pairs_total": len(pairs),
        "ground_truth_balance": {"A": count_a, "B": count_b},
        "baselines": baselines,
        "models": models_report,
        "provenance": SIMULATION_PROVENANCE,
        "source_type": SIMULATION_SOURCE_TYPE,
        "verified": False,
    }
