from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from hai.planning.search import (
    MOVE_ACTIONS,
    SIMULATION_PROVENANCE,
    SIMULATION_SOURCE_TYPE,
    PlanningError,
    PlanResult,
    compact_state_key,
    gridworld_heuristic,
)
from hai.world.gridworld import AGENT, GOAL, HAZARD, layout_hash, validate_state_invariants


class SimulatorProtocol(Protocol):
    """Protocol satisfied by WorldModelSimulator and offline unit-test mock simulators."""

    model_version: str
    checkpoint_sha256: str

    def rollout_batch(
        self, initial_states: np.ndarray, actions: np.ndarray, *, batch_size: int = 256
    ) -> dict[str, Any]: ...


@dataclass(slots=True)
class _BeamNode:
    state: np.ndarray
    actions: list[int]
    cum_raw_conf: float
    cum_cal_conf: float
    cum_reward: float
    h: int


def _validate_sim_bundle(bundle: dict[str, Any]) -> None:
    if bundle.get("provenance") != SIMULATION_PROVENANCE:
        raise PlanningError(
            f"simulator rollout_batch must return provenance={SIMULATION_PROVENANCE!r}"
        )
    if bundle.get("source_type") != SIMULATION_SOURCE_TYPE:
        raise PlanningError(
            f"simulator rollout_batch must return source_type={SIMULATION_SOURCE_TYPE!r}"
        )


def _calibrate_cumulative(
    simulator: Any, cum_raw_confs: np.ndarray, step_cum_cal_confs: np.ndarray
) -> np.ndarray:
    """Align frontier confidence with P26 cumulative-rollout calibrators when available."""
    has_cal = (
        getattr(simulator, "calibrator", None) is not None
        and hasattr(simulator, "_calibrate_array")
    )
    if has_cal:
        cal_from_raw = np.asarray(
            simulator._calibrate_array(cum_raw_confs.astype(np.float32)), dtype=np.float64
        )
        return np.minimum(step_cum_cal_confs, cal_from_raw)
    return step_cum_cal_confs


def _verify_goal_candidates(
    initial_state: np.ndarray,
    candidates: list[_BeamNode],
    simulator: Any,
    *,
    min_plan_confidence: float,
) -> tuple[list[tuple[_BeamNode, float]], int]:
    """Verify length>1 goal paths with one batched multi-step rollout before acceptance."""
    if not candidates:
        return [], 0
    cand_actions = np.asarray([c.actions for c in candidates], dtype=np.uint8)
    init_rep = np.repeat(initial_state[None, ...], len(candidates), axis=0)
    v_out = simulator.rollout_batch(init_rep, cand_actions)
    _validate_sim_bundle(v_out)
    peak_mem = int(v_out.get("peak_memory_bytes", 0))

    verified: list[tuple[_BeamNode, float]] = []
    states_arr = np.asarray(v_out["states"], dtype=np.uint8)
    rewards_arr = np.asarray(v_out["rewards"], dtype=np.float32)
    dones_arr = np.asarray(v_out["dones"], dtype=np.uint8)
    cal_arr = np.asarray(
        v_out.get("calibrated_confidences", v_out["raw_confidences"]), dtype=np.float64
    )

    horizon = states_arr.shape[1]
    for idx, cand in enumerate(candidates):
        safe = True
        reached_goal = False
        final_conf = float(cal_arr[idx, horizon - 1])
        for step_idx in range(horizon):
            s_step = states_arr[idx, step_idx]
            ok_step, _ = validate_state_invariants(s_step)
            if not ok_step:
                safe = False
                break
            goal_here = bool(np.any((s_step[AGENT] & s_step[GOAL]) != 0))
            hazard_here = bool(np.any((s_step[AGENT] & s_step[HAZARD]) != 0)) or (
                bool(dones_arr[idx, step_idx])
                and not goal_here
                and float(rewards_arr[idx, step_idx]) < -0.5
            )
            if hazard_here:
                safe = False
                break
            if goal_here:
                reached_goal = True
                final_conf = float(cal_arr[idx, step_idx])
                break
        if safe and reached_goal:
            eff_conf = min(cand.cum_cal_conf, final_conf)
            if eff_conf >= min_plan_confidence:
                verified.append((cand, eff_conf))
    return verified, peak_mem


def _plan_latent_jepa_search(
    initial_state: np.ndarray,
    simulator: Any,
    *,
    beam_width: int,
    max_steps: int,
    min_plan_confidence: float,
    risk_penalty: float,
    max_expansions: int,
) -> PlanResult:
    """Native continuous-latent frontier search for LatentJEPAWorldModel (lazy torch)."""
    import torch

    from hai.world.model import decode_predictions

    started = time.perf_counter()
    start = np.asarray(initial_state, dtype=np.uint8)
    model_version = str(getattr(simulator, "model_version", "world-jepa-v1"))
    ckpt_sha = getattr(simulator, "checkpoint_sha256", None)
    planner_name = f"world-model-search:{model_version}"
    grid_size = int(start.shape[1])
    model = simulator.model
    device = simulator.device

    ok, errs = validate_state_invariants(start)
    if not ok:
        return PlanResult(
            planner=planner_name,
            status="abstain" if min_plan_confidence > 0.0 else "unsolved",
            actions=[],
            path_length=0,
            node_expansions=0,
            elapsed_ms=(time.perf_counter() - started) * 1000.0,
            predicted_goal=False,
            predicted_confidence=0.0,
            provenance=SIMULATION_PROVENANCE,
            source_type=SIMULATION_SOURCE_TYPE,
            verified=False,
            checkpoint_sha256=ckpt_sha,
            metadata={
                "reason": f"invalid initial state: {errs}",
                "tau": float(min_plan_confidence),
                "latent_search": True,
            },
        )

    if bool(np.any((start[AGENT] & start[GOAL]) != 0)):
        return PlanResult(
            planner=planner_name,
            status="solved",
            actions=[],
            path_length=0,
            node_expansions=0,
            elapsed_ms=(time.perf_counter() - started) * 1000.0,
            predicted_goal=True,
            predicted_confidence=1.0,
            provenance=SIMULATION_PROVENANCE,
            source_type=SIMULATION_SOURCE_TYPE,
            verified=False,
            checkpoint_sha256=ckpt_sha,
            metadata={"tau": float(min_plan_confidence), "latent_search": True},
        )

    model.eval()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    node_expansions = 0
    batch_calls = 0
    pruned_uncertainty = 0
    pruned_hazard = 0
    pruned_invariants = 0

    with torch.no_grad():
        s0_t = torch.from_numpy(start[None, ...].astype(np.float32)).to(device)
        z0 = model.encode(s0_t)[0]
        # Beam tuples: (z, decoded_state, actions, cum_raw_conf, cum_cal_conf, cum_reward, h)
        beam: list[tuple[Any, np.ndarray, list[int], float, float, float, int]] = [
            (z0, start, [], 1.0, 1.0, 0.0, gridworld_heuristic(start))
        ]
        visited: set[tuple[Any, ...] | str] = {compact_state_key(start)}

        for _depth in range(max_steps):
            if not beam or node_expansions >= max_expansions:
                break

            num_parents = len(beam)
            num_actions = len(MOVE_ACTIONS)
            zs = torch.stack([b[0] for b in beam], dim=0).repeat_interleave(num_actions, dim=0)
            acts = torch.tensor(
                list(MOVE_ACTIONS) * num_parents, dtype=torch.long, device=device
            )
            z_next = model.predict_latent(zs, acts)
            dec = decode_predictions(model.decode(z_next), grid_size)
            batch_calls += 1
            node_expansions += num_parents

            pred_states = dec["state"].detach().cpu().numpy().astype(np.uint8)
            pred_rewards = dec["reward"].detach().cpu().numpy().astype(np.float32)
            pred_dones = dec["done"].detach().cpu().numpy().astype(np.uint8)
            step_raw = np.clip(
                dec["raw_step_conf"].detach().cpu().numpy().astype(np.float64), 0.0, 1.0
            )
            parent_raw = np.repeat(
                np.asarray([b[3] for b in beam], dtype=np.float64), num_actions
            )
            cum_raw_arr = parent_raw * step_raw
            if hasattr(simulator, "_calibrate_array"):
                cum_cal_arr = np.asarray(
                    simulator._calibrate_array(cum_raw_arr.astype(np.float32)), dtype=np.float64
                )
            else:
                cum_cal_arr = cum_raw_arr

            goal_candidates: list[tuple[list[int], float, float]] = []
            next_level_by_key: dict[
                tuple[Any, ...] | str,
                tuple[Any, np.ndarray, list[int], float, float, float, int],
            ] = {}

            for idx in range(num_parents * num_actions):
                parent = beam[idx // num_actions]
                action = MOVE_ACTIONS[idx % num_actions]
                s_next = pred_states[idx]
                r_step = float(pred_rewards[idx])
                d_step = bool(pred_dones[idx])
                c_raw = float(cum_raw_arr[idx])
                c_cal = float(cum_cal_arr[idx])

                ok_inv, _ = validate_state_invariants(s_next)
                pred_goal = bool(np.any((s_next[AGENT] & s_next[GOAL]) != 0))
                pred_hazard = bool(np.any((s_next[AGENT] & s_next[HAZARD]) != 0)) or (
                    d_step and not pred_goal and r_step < -0.5
                )

                if pred_hazard:
                    pruned_hazard += 1
                    continue
                if min_plan_confidence > 0.0 and not ok_inv:
                    pruned_invariants += 1
                    continue

                child_actions = [*parent[2], action]
                child_reward = parent[5] + r_step

                if pred_goal:
                    if min_plan_confidence > 0.0 and c_cal < min_plan_confidence:
                        pruned_uncertainty += 1
                        continue
                    goal_candidates.append((child_actions, c_cal, child_reward))
                    continue

                if d_step:
                    continue
                if min_plan_confidence > 0.0 and c_cal < min_plan_confidence:
                    pruned_uncertainty += 1
                    continue

                key: tuple[Any, ...] | str = (
                    compact_state_key(s_next) if ok_inv else layout_hash(s_next)
                )
                if key in visited:
                    continue

                cand = (
                    z_next[idx],
                    s_next,
                    child_actions,
                    c_raw,
                    c_cal,
                    child_reward,
                    gridworld_heuristic(s_next),
                )
                existing = next_level_by_key.get(key)
                if existing is None or (c_cal, child_reward) > (existing[4], existing[5]):
                    next_level_by_key[key] = cand

            if goal_candidates:
                goal_candidates.sort(key=lambda item: (-item[1], -item[2], tuple(item[0])))
                best_actions, best_conf, _ = goal_candidates[0]
                peak_mem = (
                    int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0
                )
                return PlanResult(
                    planner=planner_name,
                    status="solved",
                    actions=best_actions,
                    path_length=len(best_actions),
                    node_expansions=node_expansions,
                    elapsed_ms=(time.perf_counter() - started) * 1000.0,
                    predicted_goal=True,
                    predicted_confidence=float(best_conf),
                    provenance=SIMULATION_PROVENANCE,
                    source_type=SIMULATION_SOURCE_TYPE,
                    verified=False,
                    checkpoint_sha256=ckpt_sha,
                    metadata={
                        "tau": float(min_plan_confidence),
                        "beam_width": int(beam_width),
                        "batch_calls": batch_calls,
                        "peak_memory_bytes": peak_mem,
                        "pruned_uncertainty": pruned_uncertainty,
                        "pruned_hazard": pruned_hazard,
                        "pruned_invariants": pruned_invariants,
                        "latent_search": True,
                    },
                )

            if not next_level_by_key:
                break
            visited.update(next_level_by_key.keys())
            ranked = sorted(
                next_level_by_key.values(),
                key=lambda node: (
                    len(node[2]) + node[6] - 0.5 * node[5] + risk_penalty * (1.0 - node[4]),
                    node[6],
                    -node[4],
                    tuple(node[2]),
                ),
            )
            beam = ranked[:beam_width]

    peak_mem = int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0
    return PlanResult(
        planner=planner_name,
        status="abstain" if min_plan_confidence > 0.0 else "unsolved",
        actions=[],
        path_length=0,
        node_expansions=node_expansions,
        elapsed_ms=(time.perf_counter() - started) * 1000.0,
        predicted_goal=False,
        predicted_confidence=0.0,
        provenance=SIMULATION_PROVENANCE,
        source_type=SIMULATION_SOURCE_TYPE,
        verified=False,
        checkpoint_sha256=ckpt_sha,
        metadata={
            "reason": "no safe latent goal trajectory cleared min_plan_confidence",
            "tau": float(min_plan_confidence),
            "beam_width": int(beam_width),
            "batch_calls": batch_calls,
            "peak_memory_bytes": peak_mem,
            "pruned_uncertainty": pruned_uncertainty,
            "pruned_hazard": pruned_hazard,
            "pruned_invariants": pruned_invariants,
            "latent_search": True,
        },
    )


def plan_world_model_search(
    initial_state: np.ndarray,
    simulator: Any,
    *,
    beam_width: int = 12,
    max_steps: int = 24,
    min_plan_confidence: float = 0.70,
    risk_penalty: float = 0.0,
    max_expansions: int = 6000,
    verify_goal_rollout: bool = True,
) -> PlanResult:
    """Batched uncertainty-aware beam/best-first search over a learned world model."""
    if beam_width < 1:
        raise PlanningError(f"beam_width must be >= 1, got {beam_width}")
    if max_steps < 1:
        raise PlanningError(f"max_steps must be >= 1, got {max_steps}")

    if getattr(simulator, "architecture", "") == "latent_jepa_world_model" and hasattr(
        getattr(simulator, "model", None), "predict_latent"
    ):
        return _plan_latent_jepa_search(
            initial_state,
            simulator,
            beam_width=beam_width,
            max_steps=max_steps,
            min_plan_confidence=min_plan_confidence,
            risk_penalty=risk_penalty,
            max_expansions=max_expansions,
        )

    started = time.perf_counter()
    start = np.asarray(initial_state, dtype=np.uint8)
    model_version = str(getattr(simulator, "model_version", "world-model"))
    ckpt_sha = getattr(simulator, "checkpoint_sha256", None)
    planner_name = f"world-model-search:{model_version}"

    ok, errs = validate_state_invariants(start)
    if not ok:
        return PlanResult(
            planner=planner_name,
            status="abstain" if min_plan_confidence > 0.0 else "unsolved",
            actions=[],
            path_length=0,
            node_expansions=0,
            elapsed_ms=(time.perf_counter() - started) * 1000.0,
            predicted_goal=False,
            predicted_confidence=0.0,
            provenance=SIMULATION_PROVENANCE,
            source_type=SIMULATION_SOURCE_TYPE,
            verified=False,
            checkpoint_sha256=ckpt_sha,
            metadata={
                "reason": f"invalid initial state: {errs}",
                "tau": float(min_plan_confidence),
            },
        )

    if bool(np.any((start[AGENT] & start[GOAL]) != 0)):
        return PlanResult(
            planner=planner_name,
            status="solved",
            actions=[],
            path_length=0,
            node_expansions=0,
            elapsed_ms=(time.perf_counter() - started) * 1000.0,
            predicted_goal=True,
            predicted_confidence=1.0,
            provenance=SIMULATION_PROVENANCE,
            source_type=SIMULATION_SOURCE_TYPE,
            verified=False,
            checkpoint_sha256=ckpt_sha,
            metadata={"tau": float(min_plan_confidence), "beam_width": int(beam_width)},
        )

    beam: list[_BeamNode] = [
        _BeamNode(
            state=start,
            actions=[],
            cum_raw_conf=1.0,
            cum_cal_conf=1.0,
            cum_reward=0.0,
            h=gridworld_heuristic(start),
        )
    ]
    visited: set[tuple[Any, ...] | str] = {compact_state_key(start)}
    node_expansions = 0
    peak_memory_bytes = 0
    pruned_uncertainty = 0
    pruned_hazard = 0
    pruned_invariants = 0
    batch_calls = 0

    for depth in range(max_steps):
        if not beam or node_expansions >= max_expansions:
            break

        num_parents = len(beam)
        num_actions = len(MOVE_ACTIONS)
        frontier_states = np.repeat(
            np.stack([node.state for node in beam], axis=0), num_actions, axis=0
        )
        frontier_actions = np.tile(np.asarray(MOVE_ACTIONS, dtype=np.uint8), num_parents)[:, None]

        out = simulator.rollout_batch(frontier_states, frontier_actions)
        _validate_sim_bundle(out)
        batch_calls += 1
        node_expansions += num_parents
        peak_memory_bytes = max(peak_memory_bytes, int(out.get("peak_memory_bytes", 0)))

        pred_states = np.asarray(out["states"], dtype=np.uint8)[:, 0]
        pred_rewards = np.asarray(out["rewards"], dtype=np.float32)[:, 0]
        pred_dones = np.asarray(out["dones"], dtype=np.uint8)[:, 0]
        step_raw = np.clip(np.asarray(out["raw_confidences"], dtype=np.float64)[:, 0], 0.0, 1.0)
        step_cal = np.clip(
            np.asarray(out.get("calibrated_confidences", step_raw), dtype=np.float64)[:, 0],
            0.0,
            1.0,
        )

        parent_raw = np.repeat(np.asarray([n.cum_raw_conf for n in beam], dtype=np.float64), 4)
        parent_cal = np.repeat(np.asarray([n.cum_cal_conf for n in beam], dtype=np.float64), 4)
        cum_raw_arr = parent_raw * step_raw
        cum_cal_arr = _calibrate_cumulative(simulator, cum_raw_arr, parent_cal * step_cal)

        goal_candidates: list[_BeamNode] = []
        next_level_by_key: dict[tuple[Any, ...] | str, _BeamNode] = {}

        for child_idx in range(num_parents * num_actions):
            parent = beam[child_idx // num_actions]
            action = MOVE_ACTIONS[child_idx % num_actions]
            s_next = pred_states[child_idx]
            r_step = float(pred_rewards[child_idx])
            d_step = bool(pred_dones[child_idx])
            c_raw = float(cum_raw_arr[child_idx])
            c_cal = float(cum_cal_arr[child_idx])

            ok_inv, _ = validate_state_invariants(s_next)
            pred_goal = bool(np.any((s_next[AGENT] & s_next[GOAL]) != 0))
            pred_hazard = bool(np.any((s_next[AGENT] & s_next[HAZARD]) != 0)) or (
                d_step and not pred_goal and r_step < -0.5
            )

            if pred_hazard:
                pruned_hazard += 1
                continue
            if min_plan_confidence > 0.0 and not ok_inv:
                pruned_invariants += 1
                continue

            child_actions = [*parent.actions, action]
            child_reward = parent.cum_reward + r_step

            if pred_goal:
                if min_plan_confidence > 0.0 and c_cal < min_plan_confidence:
                    pruned_uncertainty += 1
                    continue
                goal_candidates.append(
                    _BeamNode(
                        state=s_next,
                        actions=child_actions,
                        cum_raw_conf=c_raw,
                        cum_cal_conf=c_cal,
                        cum_reward=child_reward,
                        h=0,
                    )
                )
                continue

            if d_step:
                continue
            if min_plan_confidence > 0.0 and c_cal < min_plan_confidence:
                pruned_uncertainty += 1
                continue

            key: tuple[Any, ...] | str = (
                compact_state_key(s_next) if ok_inv else layout_hash(s_next)
            )
            if key in visited:
                continue

            child_node = _BeamNode(
                state=s_next,
                actions=child_actions,
                cum_raw_conf=c_raw,
                cum_cal_conf=c_cal,
                cum_reward=child_reward,
                h=gridworld_heuristic(s_next),
            )
            existing = next_level_by_key.get(key)
            if existing is None or (child_node.cum_cal_conf, child_node.cum_reward) > (
                existing.cum_cal_conf,
                existing.cum_reward,
            ):
                next_level_by_key[key] = child_node

        if goal_candidates:
            accepted: list[tuple[_BeamNode, float]]
            if min_plan_confidence > 0.0 and verify_goal_rollout and (depth + 1) > 1:
                accepted, v_mem = _verify_goal_candidates(
                    start,
                    goal_candidates,
                    simulator,
                    min_plan_confidence=min_plan_confidence,
                )
                batch_calls += 1
                peak_memory_bytes = max(peak_memory_bytes, v_mem)
            else:
                accepted = [(c, c.cum_cal_conf) for c in goal_candidates]

            if accepted:
                best_node, best_conf = min(
                    accepted,
                    key=lambda item: (
                        -item[1],
                        -item[0].cum_reward,
                        tuple(item[0].actions),
                    ),
                )
                return PlanResult(
                    planner=planner_name,
                    status="solved",
                    actions=best_node.actions,
                    path_length=len(best_node.actions),
                    node_expansions=node_expansions,
                    elapsed_ms=(time.perf_counter() - started) * 1000.0,
                    predicted_goal=True,
                    predicted_confidence=float(best_conf),
                    provenance=SIMULATION_PROVENANCE,
                    source_type=SIMULATION_SOURCE_TYPE,
                    verified=False,
                    checkpoint_sha256=ckpt_sha,
                    metadata={
                        "tau": float(min_plan_confidence),
                        "beam_width": int(beam_width),
                        "batch_calls": batch_calls,
                        "peak_memory_bytes": peak_memory_bytes,
                        "pruned_uncertainty": pruned_uncertainty,
                        "pruned_hazard": pruned_hazard,
                        "pruned_invariants": pruned_invariants,
                    },
                )

        if not next_level_by_key:
            break

        visited.update(next_level_by_key.keys())
        ranked = sorted(
            next_level_by_key.values(),
            key=lambda node: (
                len(node.actions)
                + node.h
                - 0.5 * node.cum_reward
                + risk_penalty * (1.0 - node.cum_cal_conf),
                node.h,
                -node.cum_cal_conf,
                tuple(node.actions),
            ),
        )
        beam = ranked[:beam_width]

    return PlanResult(
        planner=planner_name,
        status="abstain" if min_plan_confidence > 0.0 else "unsolved",
        actions=[],
        path_length=0,
        node_expansions=node_expansions,
        elapsed_ms=(time.perf_counter() - started) * 1000.0,
        predicted_goal=False,
        predicted_confidence=0.0,
        provenance=SIMULATION_PROVENANCE,
        source_type=SIMULATION_SOURCE_TYPE,
        verified=False,
        checkpoint_sha256=ckpt_sha,
        metadata={
            "reason": "no safe goal trajectory cleared min_plan_confidence",
            "tau": float(min_plan_confidence),
            "beam_width": int(beam_width),
            "batch_calls": batch_calls,
            "peak_memory_bytes": peak_memory_bytes,
            "pruned_uncertainty": pruned_uncertainty,
            "pruned_hazard": pruned_hazard,
            "pruned_invariants": pruned_invariants,
        },
    )


class WorldSearchPlanner:
    """Reusable batched uncertainty-aware world-model planner."""

    def __init__(
        self,
        simulator: Any,
        *,
        beam_width: int = 12,
        max_steps: int = 24,
        min_plan_confidence: float = 0.70,
        risk_penalty: float = 0.0,
        max_expansions: int = 6000,
        verify_goal_rollout: bool = True,
    ) -> None:
        self.simulator = simulator
        self.beam_width = int(beam_width)
        self.max_steps = int(max_steps)
        self.min_plan_confidence = float(min_plan_confidence)
        self.risk_penalty = float(risk_penalty)
        self.max_expansions = int(max_expansions)
        self.verify_goal_rollout = bool(verify_goal_rollout)

    def plan(self, initial_state: np.ndarray) -> PlanResult:
        return plan_world_model_search(
            initial_state,
            self.simulator,
            beam_width=self.beam_width,
            max_steps=self.max_steps,
            min_plan_confidence=self.min_plan_confidence,
            risk_penalty=self.risk_penalty,
            max_expansions=self.max_expansions,
            verify_goal_rollout=self.verify_goal_rollout,
        )
