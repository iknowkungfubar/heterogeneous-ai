from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from hai.planning import (
    EXACT_PROVENANCE,
    SIMULATION_PROVENANCE,
    SIMULATION_SOURCE_TYPE,
    PlanResult,
    WorldSearchPlanner,
    build_counterfactual_pairs,
    compare_counterfactual_actions,
    compare_counterfactual_intervention,
    evaluate_counterfactual_benchmark,
    execute_plan_in_env,
    gridworld_heuristic,
    plan_astar,
    plan_bfs,
    plan_random_walk,
    plan_world_model_search,
)
from hai.planning.evaluate import evaluate_planning, generate_long_horizon_stress_layouts
from hai.world.gridworld import (
    AGENT,
    BOX,
    GOAL,
    HAZARD,
    KEY,
    LOCKED_DOOR,
    PLANES,
    WALL,
    generate_gridworld_dataset,
    step_state,
)


def _blank_bordered_grid(size: int = 8) -> np.ndarray:
    state = np.zeros((len(PLANES), size, size), dtype=np.uint8)
    state[WALL, 0, :] = 1
    state[WALL, -1, :] = 1
    state[WALL, :, 0] = 1
    state[WALL, :, -1] = 1
    return state


def _make_obstacle_layout() -> np.ndarray:
    s0 = _blank_bordered_grid(8)
    s0[AGENT, 1, 1] = 1
    s0[WALL, 1, 3] = 1
    s0[WALL, 2, 3] = 1
    s0[WALL, 3, 3] = 1
    s0[KEY, 4, 1] = 1
    s0[LOCKED_DOOR, 4, 3] = 1
    s0[HAZARD, 2, 2] = 1
    s0[HAZARD, 5, 5] = 1
    s0[BOX, 3, 5] = 1
    s0[GOAL, 4, 6] = 1
    return s0


class _ExactMockSimulator:
    """Pure-Python exact GridWorld mock simulator implementing rollout_batch."""

    model_version = "mock-exact"
    checkpoint_sha256 = "mock-exact-sha256"

    def __init__(self, *, step_confidence: float = 0.99) -> None:
        self.step_confidence = float(step_confidence)

    def rollout_batch(
        self, initial_states: np.ndarray, actions: np.ndarray, *, batch_size: int = 256
    ) -> dict[str, object]:
        del batch_size
        n, horizon = actions.shape
        grid_size = int(initial_states.shape[2])
        pred_states = np.zeros((n, horizon, len(PLANES), grid_size, grid_size), dtype=np.uint8)
        pred_rewards = np.zeros((n, horizon), dtype=np.float32)
        pred_dones = np.zeros((n, horizon), dtype=np.uint8)
        raw_conf = np.zeros((n, horizon), dtype=np.float32)

        for idx in range(n):
            cur = np.asarray(initial_states[idx], dtype=np.uint8).copy()
            cum = 1.0
            for step in range(horizon):
                nxt, rew, done, _ = step_state(cur, int(actions[idx, step]))
                cum *= self.step_confidence
                pred_states[idx, step] = nxt
                pred_rewards[idx, step] = rew
                pred_dones[idx, step] = int(done)
                raw_conf[idx, step] = cum
                cur = nxt

        return {
            "states": pred_states,
            "rewards": pred_rewards,
            "dones": pred_dones,
            "raw_confidences": raw_conf,
            "calibrated_confidences": raw_conf.copy(),
            "provenance": SIMULATION_PROVENANCE,
            "source_type": SIMULATION_SOURCE_TYPE,
            "model_version": self.model_version,
            "checkpoint_sha256": self.checkpoint_sha256,
            "peak_memory_bytes": 0,
        }


class _HallucinatingMockSimulator:
    """Mock imperfect simulator that hallucinates a fake 1-step goal shortcut at low conf."""

    model_version = "mock-hallucinator"
    checkpoint_sha256 = "mock-hallucinator-sha256"

    def __init__(self, *, hallucinated_conf: float = 0.35, corrupt_invariant: bool = False) -> None:
        self.hallucinated_conf = float(hallucinated_conf)
        self.corrupt_invariant = bool(corrupt_invariant)

    def rollout_batch(
        self, initial_states: np.ndarray, actions: np.ndarray, *, batch_size: int = 256
    ) -> dict[str, object]:
        del batch_size
        n, horizon = actions.shape
        grid_size = int(initial_states.shape[2])
        pred_states = np.zeros((n, horizon, len(PLANES), grid_size, grid_size), dtype=np.uint8)
        pred_rewards = np.full((n, horizon), 1.0, dtype=np.float32)
        pred_dones = np.ones((n, horizon), dtype=np.uint8)
        raw_conf = np.full((n, horizon), self.hallucinated_conf, dtype=np.float32)

        for idx in range(n):
            s0 = np.asarray(initial_states[idx], dtype=np.uint8).copy()
            fake = s0.copy()
            fake[AGENT] = 0
            if self.corrupt_invariant:
                # Place two agents (invalid invariant) on goal and elsewhere
                fake[AGENT] = fake[GOAL].copy()
                fake[AGENT, 1, 1] = 1
            else:
                fake[AGENT] = fake[GOAL].copy()
            for step in range(horizon):
                pred_states[idx, step] = fake

        return {
            "states": pred_states,
            "rewards": pred_rewards,
            "dones": pred_dones,
            "raw_confidences": raw_conf,
            "calibrated_confidences": raw_conf.copy(),
            "provenance": SIMULATION_PROVENANCE,
            "source_type": SIMULATION_SOURCE_TYPE,
            "model_version": self.model_version,
            "checkpoint_sha256": self.checkpoint_sha256,
            "peak_memory_bytes": 0,
        }


def test_exact_bfs_astar_heuristic_and_execution() -> None:
    s0 = _make_obstacle_layout()
    bfs = plan_bfs(s0, max_steps=24)
    astar = plan_astar(s0, max_steps=24)

    assert bfs.status == "solved"
    assert astar.status == "solved"
    assert bfs.provenance == EXACT_PROVENANCE and bfs.verified is True
    assert astar.provenance == EXACT_PROVENANCE and astar.verified is True
    assert astar.path_length == bfs.path_length
    assert astar.node_expansions < bfs.node_expansions

    # Heuristic admissibility along optimal path
    cur = s0.copy()
    for idx, act in enumerate(astar.actions):
        remaining = len(astar.actions) - idx
        assert gridworld_heuristic(cur) <= remaining
        cur, _, _, _ = step_state(cur, act)
    assert gridworld_heuristic(cur) == 0

    exec_ok = execute_plan_in_env(s0, astar.actions)
    assert exec_ok["goal_reached"] is True
    assert exec_ok["hazard_hit"] is False
    assert exec_ok["steps_executed"] == astar.path_length
    assert exec_ok["illegal_actions"] == 0
    assert exec_ok["provenance"] == EXACT_PROVENANCE

    # Unsolvable grid returns unsolved cleanly
    walled = s0.copy()
    walled[WALL, 1, 2] = 1
    walled[WALL, 2, 1] = 1
    assert plan_bfs(walled, max_steps=24).status == "unsolved"
    assert plan_astar(walled, max_steps=24).status == "unsolved"

    # Random walk returns valid PlanResult
    rw = plan_random_walk(s0, max_steps=10, seed=1337)
    assert rw.provenance == EXACT_PROVENANCE and rw.path_length <= 10


def test_plan_result_enforces_simulation_unverified_contract() -> None:
    with pytest.raises(ValueError, match="verified=False"):
        PlanResult(
            planner="bad",
            status="solved",
            actions=[1],
            path_length=1,
            node_expansions=1,
            elapsed_ms=0.1,
            predicted_goal=True,
            predicted_confidence=0.9,
            provenance=SIMULATION_PROVENANCE,
            source_type=SIMULATION_SOURCE_TYPE,
            verified=True,
        )


def test_batched_world_model_search_and_uncertainty_abstention() -> None:
    s0 = _make_obstacle_layout()
    exact_sim = _ExactMockSimulator(step_confidence=0.99)
    planner = WorldSearchPlanner(
        exact_sim, beam_width=12, max_steps=24, min_plan_confidence=0.70
    )
    res = planner.plan(s0)
    assert res.status == "solved"
    assert res.provenance == SIMULATION_PROVENANCE
    assert res.source_type == SIMULATION_SOURCE_TYPE
    assert res.verified is False
    assert res.checkpoint_sha256 == "mock-exact-sha256"
    exec_res = execute_plan_in_env(s0, res.actions)
    assert exec_res["goal_reached"] is True
    assert exec_res["hazard_hit"] is False

    # Imperfect hallucinating model: tau=0.70 must abstain (0% model-induced failure),
    # whereas tau=0.0 blindly accepts the hallucinated path and fails in GridWorldEnv.
    hal_sim = _HallucinatingMockSimulator(hallucinated_conf=0.35)
    safe_res = plan_world_model_search(
        s0, hal_sim, beam_width=8, max_steps=16, min_plan_confidence=0.70
    )
    assert safe_res.status == "abstain"
    assert safe_res.actions == []
    assert safe_res.predicted_goal is False
    assert safe_res.provenance == SIMULATION_PROVENANCE
    assert safe_res.verified is False

    blind_res = plan_world_model_search(
        s0, hal_sim, beam_width=8, max_steps=16, min_plan_confidence=0.0
    )
    assert blind_res.status == "solved"
    assert blind_res.predicted_goal is True
    blind_exec = execute_plan_in_env(s0, blind_res.actions)
    assert blind_exec["goal_reached"] is False

    # Invariant-violating prediction is pruned under tau > 0
    bad_inv_sim = _HallucinatingMockSimulator(hallucinated_conf=0.99, corrupt_invariant=True)
    inv_res = plan_world_model_search(
        s0, bad_inv_sim, beam_width=8, max_steps=6, min_plan_confidence=0.70
    )
    assert inv_res.status == "abstain"


def test_counterfactual_apis_l1_interventions_and_benchmark() -> None:
    s_obs = _make_obstacle_layout()
    exact_sim = _ExactMockSimulator(step_confidence=0.99)
    opt_actions = plan_bfs(s_obs, max_steps=24).actions

    # 1. Action counterfactual (optimal vs hazard step)
    cf_act = compare_counterfactual_actions(s_obs, opt_actions, [2, 4], exact_sim)
    assert cf_act["provenance"] == SIMULATION_PROVENANCE
    assert cf_act["source_type"] == SIMULATION_SOURCE_TYPE
    assert cf_act["verified"] is False
    assert cf_act["checkpoint_sha256"] == "mock-exact-sha256"
    assert cf_act["preferred_branch"] == "A"
    assert cf_act["predicted_reward_delta"] > 0.5

    # 2. State intervention (removing key breaks optimal trajectory)
    s_no_key = s_obs.copy()
    s_no_key[KEY] = 0
    cf_int = compare_counterfactual_intervention(s_obs, s_no_key, opt_actions, exact_sim)
    assert cf_int["provenance"] == SIMULATION_PROVENANCE
    assert cf_int["verified"] is False
    assert cf_int["preferred_branch"] == "A"
    assert cf_int["predicted_terminal_delta"]["goal_delta"] == 1

    # 3. Include L=1 adjacent-goal layout + multi-step layouts in benchmark builder
    s_adj = _blank_bordered_grid(8)
    s_adj[AGENT, 2, 2] = 1
    s_adj[GOAL, 2, 3] = 1
    layouts = [
        ("hash_obs_0", s_obs),
        ("hash_adj_1", s_adj),
        ("hash_obs_2", s_obs),
        ("hash_adj_3", s_adj),
    ]
    pairs = build_counterfactual_pairs(layouts, max_steps=24)
    assert len(pairs) == 8
    labels = [p["gt_preferred"] for p in pairs]
    assert labels.count("A") == 4 and labels.count("B") == 4

    report = evaluate_counterfactual_benchmark(
        layouts, {"exact-mock": exact_sim}, seeds=(1337,), iterations=20
    )
    assert report["models"]["exact-mock"]["ranking_accuracy"] == pytest.approx(1.0)
    assert report["models"]["exact-mock"]["simulation_provenance_rate"] == pytest.approx(1.0)
    assert report["models"]["exact-mock"]["unverified_rate"] == pytest.approx(1.0)
    assert report["baselines"]["copy-state"]["ranking_accuracy"] == pytest.approx(0.0)


def test_cli_plan_evaluate_astar_lazy_no_torch(tmp_path: Path) -> None:
    world_cfg = {
        "id": "world-model-v1",
        "environment": "gridworld",
        "architecture": "gridworld_transition_cnn",
        "initialization": "random",
        "grid_size": 8,
        "num_planes": 8,
        "num_actions": 5,
        "train_layouts": 6,
        "validation_layouts": 4,
        "test_layouts": 4,
        "trajectories_per_layout": 2,
        "rollout_steps": 10,
        "seed": 1337,
        "data_dir": "data/world/gridworld-v1",
    }
    world_cfg_path = tmp_path / "world.yaml"
    world_cfg_path.write_text(yaml.safe_dump(world_cfg), encoding="utf-8")
    generate_gridworld_dataset(world_cfg_path, tmp_path, overwrite=True)

    plan_cfg = {
        "id": "gridworld-plan-test",
        "environment": "gridworld",
        "dataset_dir": "data/world/gridworld-v1",
        "max_steps": 24,
        "max_expansions": 6000,
        "beam_width": 8,
        "min_plan_confidence": 0.70,
        "bootstrap_seeds": [1337],
        "bootstrap_iterations": 20,
        "output_dir": "artifacts/planning",
    }
    plan_cfg_path = tmp_path / "plan.yaml"
    plan_cfg_path.write_text(yaml.safe_dump(plan_cfg), encoding="utf-8")

    repo_root = Path(__file__).resolve().parents[2]
    env = dict(os.environ)
    env.pop("MLFLOW_TRACKING_URI", None)
    env["PYTHONPATH"] = str(repo_root / "src")
    script = (
        "import os, sys; "
        f"os.chdir({str(tmp_path)!r}); "
        "from hai.cli.main import main; "
        f"rc = main(['plan', 'evaluate', '--planner', 'astar', '--environment', 'gridworld', "
        f"'--split', 'validation', '--config', {str(plan_cfg_path)!r}]); "
        "assert rc == 0; "
        "assert 'torch' not in sys.modules, 'torch must remain unimported'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    payload = json.loads(proc.stdout)
    assert payload["planners"]["astar"]["real_goal_success_rate"] == pytest.approx(1.0)
    assert payload["planners"]["astar"]["path_optimality_ratio"] == pytest.approx(1.0)
    assert Path(payload["report_path"]).with_suffix(".json.sha256").is_file()


def test_long_horizon_stress_layout_generator() -> None:
    s_obs = _make_obstacle_layout()
    excluded = {"dummy_hash"}
    layouts = generate_long_horizon_stress_layouts(
        count=4, min_bfs_steps=10, max_steps=24, seed=10001, exclude_hashes=excluded
    )
    assert len(layouts) == 4
    hashes = [h for h, _ in layouts]
    assert len(set(hashes)) == 4
    for _, state in layouts:
        bfs = plan_bfs(state, max_steps=24)
        assert bfs.status == "solved" and bfs.path_length >= 10
    assert s_obs.shape == (8, 8, 8)


def test_planning_end_to_end_with_torch_world_model(tmp_path: Path) -> None:
    pytest.importorskip("torch", exc_type=ImportError)
    from hai.world.model import train_world_model
    from hai.world.simulator import WorldModelSimulator

    world_cfg = {
        "id": "world-model-v1",
        "environment": "gridworld",
        "architecture": "gridworld_transition_cnn",
        "initialization": "random",
        "objective": "predict_next_state",
        "grid_size": 8,
        "num_planes": 8,
        "num_actions": 5,
        "train_layouts": 6,
        "validation_layouts": 4,
        "test_layouts": 4,
        "trajectories_per_layout": 2,
        "rollout_steps": 10,
        "seed": 1337,
        "bootstrap_seeds": [1337],
        "bootstrap_iterations": 20,
        "hidden_dim": 32,
        "num_blocks": 2,
        "rollout_train_horizon": 2,
        "epochs": 2,
        "batch_size": 16,
        "learning_rate": 0.002,
        "weight_decay": 0.0001,
        "data_dir": "data/world/gridworld-v1",
        "output_dir": "artifacts/world/world-model-v1",
    }
    jepa_cfg = {
        **world_cfg,
        "id": "world-jepa-v1",
        "architecture": "latent_jepa_world_model",
        "objective": "latent_jepa_rollout",
        "latent_dim": 32,
        "encoder_blocks": 1,
        "predictor_blocks": 1,
        "decoder_blocks": 1,
        "output_dir": "artifacts/world/world-jepa-v1",
    }
    world_cfg_path = tmp_path / "world.yaml"
    jepa_cfg_path = tmp_path / "world-jepa.yaml"
    world_cfg_path.write_text(yaml.safe_dump(world_cfg), encoding="utf-8")
    jepa_cfg_path.write_text(yaml.safe_dump(jepa_cfg), encoding="utf-8")
    generate_gridworld_dataset(world_cfg_path, tmp_path, overwrite=True)
    train_world_model(world_cfg_path, tmp_path)
    train_world_model(jepa_cfg_path, tmp_path)

    sim = WorldModelSimulator.load(tmp_path / "artifacts/world/world-model-v1", device="cpu")
    s0 = _make_obstacle_layout()
    plan = plan_world_model_search(s0, sim, beam_width=6, max_steps=12, min_plan_confidence=0.10)
    assert plan.provenance == SIMULATION_PROVENANCE
    assert plan.verified is False
    assert plan.checkpoint_sha256 == sim.checkpoint_sha256

    plan_cfg = {
        "id": "gridworld-plan-e2e",
        "environment": "gridworld",
        "dataset_dir": "data/world/gridworld-v1",
        "world_model_dir": "artifacts/world/world-model-v1",
        "jepa_model_dir": "artifacts/world/world-jepa-v1",
        "max_steps": 16,
        "max_expansions": 2000,
        "beam_width": 8,
        "min_plan_confidence": 0.50,
        "stress_test_layouts_val": 2,
        "stress_min_bfs_steps": 6,
        "stress_seed_val": 10001,
        "bootstrap_seeds": [1337],
        "bootstrap_iterations": 20,
        "output_dir": "artifacts/planning",
    }
    plan_cfg_path = tmp_path / "plan.yaml"
    plan_cfg_path.write_text(yaml.safe_dump(plan_cfg), encoding="utf-8")

    report = evaluate_planning(
        plan_cfg_path,
        tmp_path,
        planner="all",
        environment="gridworld",
        split="validation",
        require_real_checkpoints=True,
        include_counterfactual=True,
    )
    assert "world-model-v1" in report["planners"]
    assert "world-jepa-v1" in report["planners"]
    assert report["counterfactual"]["provenance"] == SIMULATION_PROVENANCE
    assert Path(report["report_path"]).with_suffix(".json.sha256").is_file()
