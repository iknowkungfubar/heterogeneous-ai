from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from hai.world.gridworld import (
    AGENT,
    BOX,
    GOAL,
    HAS_KEY,
    HAZARD,
    KEY,
    LOCKED_DOOR,
    PLANES,
    WALL,
    GridWorldEnv,
    WorldDataError,
    generate_gridworld_dataset,
    is_solvable_bfs,
    load_gridworld_split,
    solve_bfs,
    step_state,
    validate_state_invariants,
    verify_gridworld_dataset,
)
from hai.world.rollouts import (
    SIMULATION_PROVENANCE,
    SIMULATION_SOURCE_TYPE,
    CopyStateBaseline,
    LinearTransitionBaseline,
    NaiveKinematicsBaseline,
    compute_horizon_metrics,
    paired_bootstrap_delta_ci,
)


def _blank_bordered_grid(size: int = 8) -> np.ndarray:
    state = np.zeros((len(PLANES), size, size), dtype=np.uint8)
    state[WALL, 0, :] = 1
    state[WALL, -1, :] = 1
    state[WALL, :, 0] = 1
    state[WALL, :, -1] = 1
    return state


def _write_tiny_world_configs(tmp_path: Path) -> tuple[Path, Path]:
    world_cfg = {
        "id": "world-model-v1",
        "environment": "gridworld",
        "architecture": "gridworld_transition_cnn",
        "initialization": "random",
        "objective": "predict_next_state",
        "grid_size": 8,
        "num_planes": 8,
        "num_actions": 5,
        "train_layouts": 8,
        "validation_layouts": 4,
        "test_layouts": 4,
        "trajectories_per_layout": 2,
        "rollout_steps": 12,
        "seed": 1337,
        "bootstrap_seeds": [1337, 2027],
        "bootstrap_iterations": 20,
        "hidden_dim": 32,
        "num_blocks": 2,
        "rollout_train_horizon": 3,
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
        "ema_decay": 0.99,
        "latent_loss_weight": 1.0,
        "var_reg_weight": 0.05,
        "output_dir": "artifacts/world/world-jepa-v1",
    }
    world_path = tmp_path / "world.yaml"
    jepa_path = tmp_path / "world-jepa.yaml"
    world_path.write_text(yaml.safe_dump(world_cfg), encoding="utf-8")
    jepa_path.write_text(yaml.safe_dump(jepa_cfg), encoding="utf-8")
    return world_path, jepa_path


def test_gridworld_physics_determinism() -> None:
    s0 = _blank_bordered_grid()
    s0[AGENT, 2, 2] = 1
    s0[WALL, 1, 2] = 1
    s0[KEY, 2, 3] = 1
    s0[LOCKED_DOOR, 2, 4] = 1
    s0[BOX, 3, 2] = 1
    s0[HAZARD, 5, 2] = 1
    s0[GOAL, 2, 5] = 1

    env = GridWorldEnv()
    env.reset(s0)

    # Stay
    s1, r1, d1, info1 = env.step("stay")
    assert np.array_equal(s1, s0)
    assert r1 == pytest.approx(-0.01)
    assert d1 is False
    assert info1["event"] == "stay"

    # Wall bump
    s2, r2, d2, info2 = env.step("up")
    assert np.array_equal(s2, s0)
    assert r2 == pytest.approx(-0.01)
    assert d2 is False
    assert info2["event"] == "wall_bump"

    # Box push down (3,2) -> (4,2) valid, then blocked by hazard at (5,2)
    s3, r3, d3, info3 = env.step("down")
    assert info3["event"] == "box_push"
    assert s3[AGENT, 3, 2] == 1
    assert s3[BOX, 4, 2] == 1
    assert r3 == pytest.approx(-0.01) and d3 is False

    s4, r4, d4, info4 = env.step("down")
    assert info4["event"] == "box_blocked"
    assert np.array_equal(s4, s3)
    assert r4 == pytest.approx(-0.01) and d4 is False

    # Move back up to (2,2), verify locked door blocks before key pickup
    env.step("up")
    s_blocked = env.state
    s_blocked[AGENT, 2, 2] = 0
    s_blocked[AGENT, 2, 3] = 1
    s_blocked[KEY, 2, 3] = 0
    s_door_check, _, _, info_door_blk = step_state(s_blocked, "right")
    assert info_door_blk["event"] == "door_blocked"
    assert s_door_check[AGENT, 2, 3] == 1

    # Key pickup (+0.19) -> unlock door -> goal (+1.0, done=True) -> absorbing
    s_key, r_key, d_key, info_key = env.step("right")
    assert info_key["event"] == "key_pickup"
    assert r_key == pytest.approx(0.19)
    assert d_key is False
    assert int(s_key[HAS_KEY].sum()) == 64
    assert int(s_key[KEY].sum()) == 0

    s_unlock, r_unlock, d_unlock, info_unlock = env.step("right")
    assert info_unlock["event"] == "door_unlock"
    assert r_unlock == pytest.approx(-0.01)
    assert d_unlock is False
    assert s_unlock[LOCKED_DOOR, 2, 4] == 0
    assert s_unlock[AGENT, 2, 4] == 1

    s_goal, r_goal, d_goal, info_goal = env.step("right")
    assert info_goal["event"] == "goal"
    assert r_goal == pytest.approx(1.0)
    assert d_goal is True

    # Terminal absorption keeps state frozen with 0.0 reward
    s_abs, r_abs, d_abs, info_abs = env.step("left")
    assert np.array_equal(s_abs, s_goal)
    assert r_abs == pytest.approx(0.0)
    assert d_abs is True
    assert info_abs["event"] == "terminal_absorbed"

    # Hazard termination check
    s_haz = _blank_bordered_grid()
    s_haz[AGENT, 2, 2] = 1
    s_haz[HAZARD, 2, 3] = 1
    s_haz[GOAL, 6, 6] = 1
    _, r_h, d_h, info_h = step_state(s_haz, "right")
    assert info_h["event"] == "hazard"
    assert r_h == pytest.approx(-1.0)
    assert d_h is True


def test_validate_state_invariants_and_bfs() -> None:
    valid = _blank_bordered_grid()
    valid[AGENT, 1, 1] = 1
    valid[GOAL, 1, 4] = 1
    ok, errs = validate_state_invariants(valid)
    assert ok and not errs
    path = solve_bfs(valid)
    assert path == [4, 4, 4]
    assert is_solvable_bfs(valid) is True

    # Unsolvable goal walled off
    blocked = valid.copy()
    blocked[WALL, 1, 3] = 1
    blocked[WALL, 2, 4] = 1
    blocked[WALL, 1, 5] = 1
    assert is_solvable_bfs(blocked) is False

    # Invalid states
    no_agent = valid.copy()
    no_agent[AGENT, 1, 1] = 0
    assert validate_state_invariants(no_agent)[0] is False

    two_agents = valid.copy()
    two_agents[AGENT, 2, 2] = 1
    assert validate_state_invariants(two_agents)[0] is False

    bad_hk = valid.copy()
    bad_hk[HAS_KEY, 0, 0] = 1
    assert validate_state_invariants(bad_hk)[0] is False


def test_generate_and_verify_gridworld_dataset_disjoint_and_tamper(tmp_path: Path) -> None:
    world_cfg, _ = _write_tiny_world_configs(tmp_path)
    summary = generate_gridworld_dataset(world_cfg, tmp_path, overwrite=True)
    assert summary["ok"] is True
    assert summary["external_download"] is False
    assert summary["source_overlap_with_train"] is False
    assert summary["splits"]["train"]["layouts"] == 8
    assert summary["splits"]["validation_cal"]["layouts"] == 2
    assert summary["splits"]["validation_eval"]["layouts"] == 2
    assert summary["splits"]["test"]["layouts"] == 4

    data_dir = tmp_path / "data/world/gridworld-v1"
    tr = load_gridworld_split(data_dir, "train")
    vc = load_gridworld_split(data_dir, "validation_cal")
    ve = load_gridworld_split(data_dir, "validation_eval")
    te = load_gridworld_split(data_dir, "test")
    assert set(tr["layout_hashes"]).isdisjoint(set(vc["layout_hashes"]) | set(ve["layout_hashes"]))
    assert (
        set(tr["layout_hashes"]) | set(vc["layout_hashes"]) | set(ve["layout_hashes"])
    ).isdisjoint(set(te["layout_hashes"]))

    # Tampering with test.npz must fail verification
    test_npz = data_dir / "test.npz"
    test_npz.write_bytes(test_npz.read_bytes() + b"tamper")
    with pytest.raises(WorldDataError, match="SHA-256 mismatch"):
        verify_gridworld_dataset(world_cfg, tmp_path)


def test_empirical_baselines_and_paired_bootstrap(tmp_path: Path) -> None:
    world_cfg, _ = _write_tiny_world_configs(tmp_path)
    generate_gridworld_dataset(world_cfg, tmp_path, overwrite=True)
    data_dir = tmp_path / "data/world/gridworld-v1"
    tr = load_gridworld_split(data_dir, "train")
    ve = load_gridworld_split(data_dir, "validation_eval")

    horizons = (1, 2, 5, 10)
    max_h = max(horizons)
    init_s = ve["states"][:, 0]
    acts = ve["actions"][:, :max_h]
    true_s = ve["states"][:, : max_h + 1]
    true_r = ve["rewards"][:, :max_h]
    true_d = ve["dones"][:, :max_h]

    lin = LinearTransitionBaseline().fit(tr["states"], tr["actions"], tr["rewards"], tr["dones"])
    for baseline in (CopyStateBaseline(), NaiveKinematicsBaseline(), lin):
        bundle = baseline.predict_rollouts(init_s, acts)
        assert bundle["provenance"] == SIMULATION_PROVENANCE
        assert bundle["source_type"] == SIMULATION_SOURCE_TYPE
        metrics = compute_horizon_metrics(
            bundle,
            true_s,
            true_r,
            true_d,
            horizons=horizons,
            seeds=[1337],
            iterations=20,
        )
        assert metrics["simulation_provenance_rate"] == 1.0
        for h in horizons:
            h_entry = metrics["horizons"][str(h)]
            assert 0.0 <= h_entry["exact_state_acc"] <= 1.0
            assert 0.0 <= h_entry["illegal_state_rate"] <= 1.0

    lo, hi = paired_bootstrap_delta_ci([1, 1, 1, 1], [0, 0, 0, 0], seeds=[1337], iterations=20)
    assert lo == pytest.approx(1.0) and hi == pytest.approx(1.0)


def test_cli_generate_gridworld_data_lazy_no_torch(tmp_path: Path) -> None:
    world_cfg, _ = _write_tiny_world_configs(tmp_path)
    repo_root = Path(__file__).resolve().parents[2]
    env = dict(os.environ)
    env.pop("MLFLOW_TRACKING_URI", None)
    env["PYTHONPATH"] = str(repo_root / "src")
    script = (
        "import os, sys; "
        f"os.chdir({str(tmp_path)!r}); "
        "from hai.cli.main import main; "
        f"rc = main(['world', 'generate-gridworld-data', '--config', {str(world_cfg)!r}]); "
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
    assert payload["ok"] is True
    assert payload["dataset_id"] == "gridworld-v1"


def test_world_models_train_calibrate_and_roundtrip(tmp_path: Path) -> None:
    pytest.importorskip("torch", exc_type=ImportError)
    from hai.common.checkpoints import CheckpointSecurityError
    from hai.world.model import train_world_model
    from hai.world.rollouts import evaluate_world_rollouts
    from hai.world.simulator import WorldModelExpert, WorldModelSimulator

    world_cfg, jepa_cfg = _write_tiny_world_configs(tmp_path)
    generate_gridworld_dataset(world_cfg, tmp_path, overwrite=True)

    meta_cnn = train_world_model(world_cfg, tmp_path)
    meta_jepa = train_world_model(jepa_cfg, tmp_path)
    assert 0 < meta_cnn["parameter_count"] < 1_500_000
    assert 0 < meta_jepa["parameter_count"] < 1_500_000
    assert (tmp_path / "artifacts/world/world-model-v1/checkpoint.pt.sha256").is_file()
    assert (tmp_path / "artifacts/world/world-model-v1/calibrator.json.sha256").is_file()
    assert (tmp_path / "artifacts/world/world-jepa-v1/checkpoint.pt.sha256").is_file()

    # Simulator loading & simulation provenance checks
    art_dir = tmp_path / "artifacts/world/world-model-v1"
    sim = WorldModelSimulator.load(art_dir, device="cpu")
    val_eval = load_gridworld_split(tmp_path / "data/world/gridworld-v1", "validation_eval")
    s0 = val_eval["states"][0, 0]
    step_out = sim.step(s0, "right")
    assert step_out.provenance == SIMULATION_PROVENANCE
    assert step_out.source_type == SIMULATION_SOURCE_TYPE
    assert step_out.next_state.shape == (8, 8, 8)
    assert set(np.unique(step_out.next_state).tolist()).issubset({0, 1})
    assert int(step_out.next_state[AGENT].sum()) == 1
    assert int(step_out.next_state[HAS_KEY].sum()) in (0, 64)

    roll_out = sim.rollout(s0, [1, 2, 3])
    assert roll_out.provenance == SIMULATION_PROVENANCE
    assert roll_out.source_type == SIMULATION_SOURCE_TYPE
    assert roll_out.states.shape == (3, 8, 8, 8)

    expert = WorldModelExpert.from_checkpoint(art_dir)
    res_ok = expert.answer("t1", json.dumps({"state": s0.tolist(), "actions": [0, 1]}))
    assert res_ok.status == "ok"
    assert res_ok.verified is False
    assert res_ok.metadata["provenance"] == SIMULATION_PROVENANCE
    assert res_ok.evidence[0].kind == SIMULATION_PROVENANCE

    res_na = expert.answer("t2", "2 + 2")
    assert res_na.status == "not_applicable"

    res_err = expert.answer("t3", "{bad json")
    assert res_err.status == "error"

    # Tamper detection on checkpoint sidecar
    sidecar = art_dir / "checkpoint.pt.sha256"
    orig_sidecar = sidecar.read_text(encoding="utf-8")
    sidecar.write_text(("0" * 64) + "  checkpoint.pt\n", encoding="utf-8")
    with pytest.raises(CheckpointSecurityError, match="SHA-256 mismatch"):
        WorldModelSimulator.load(art_dir, device="cpu")
    sidecar.write_text(orig_sidecar, encoding="utf-8")

    # End-to-end rollout evaluation across H=1,2,5,10
    val_report = evaluate_world_rollouts(
        world_cfg,
        tmp_path,
        jepa_config_path=jepa_cfg,
        horizons=(1, 2, 5, 10),
        split="validation",
        require_real_checkpoints=True,
    )
    assert val_report["provenance"] == SIMULATION_PROVENANCE
    assert "world-model-v1" in val_report["models"]
    assert "world-jepa-v1" in val_report["models"]
    assert Path(val_report["report_path"]).with_suffix(".json.sha256").is_file()
