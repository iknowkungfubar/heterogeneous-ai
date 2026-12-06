from __future__ import annotations

import json
import statistics
import time
from pathlib import Path
from typing import Any

import numpy as np

from hai.calibration.engine import calibration_metrics
from hai.common.checkpoints import write_sha256_sidecar
from hai.world.gridworld import (
    ACTION_DELTAS,
    ACTIONS,
    AGENT,
    BOX,
    HAS_KEY,
    KEY,
    LOCKED_DOOR,
    PLANES,
    load_gridworld_split,
    load_world_config,
    validate_state_invariants,
    verify_gridworld_dataset,
)

SIMULATION_PROVENANCE = "simulation"
SIMULATION_SOURCE_TYPE = "world_model_prediction"
DEFAULT_HORIZONS: tuple[int, ...] = (1, 2, 5, 10)


class RolloutEvalError(ValueError):
    """Raised when rollout evaluation configs, splits, or provenance contracts fail."""


def _percentile(values: list[float] | np.ndarray, fraction: float) -> float:
    ordered = sorted(float(v) for v in values)
    if not ordered:
        return 0.0
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def bootstrap_ci(
    values: list[int] | np.ndarray,
    *,
    seeds: list[int] | tuple[int, ...] = (1337, 2027, 31415),
    iterations: int = 1000,
) -> tuple[float, float]:
    """Compute percentile 95% bootstrap CI across multiple explicit seeds."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return (0.0, 0.0)
    estimates: list[np.ndarray] = []
    n = int(arr.shape[0])
    for seed in seeds:
        rng = np.random.default_rng(int(seed))
        idx = rng.integers(0, n, size=(iterations, n))
        estimates.append(arr[idx].mean(axis=1))
    all_est = np.concatenate(estimates, axis=0)
    return (
        float(np.quantile(all_est, 0.025)),
        float(np.quantile(all_est, 0.975)),
    )


def paired_bootstrap_delta_ci(
    model_values: list[int] | np.ndarray,
    baseline_values: list[int] | np.ndarray,
    *,
    seeds: list[int] | tuple[int, ...] = (1337, 2027, 31415),
    iterations: int = 1000,
) -> tuple[float, float]:
    """Compute paired percentile 95% bootstrap CI for (model - baseline)."""
    m_arr = np.asarray(model_values, dtype=np.float64)
    b_arr = np.asarray(baseline_values, dtype=np.float64)
    if m_arr.shape != b_arr.shape:
        raise RolloutEvalError("paired bootstrap arrays must have identical shape")
    return bootstrap_ci(m_arr - b_arr, seeds=seeds, iterations=iterations)


def _project_continuous_state(cont_states: np.ndarray, grid_size: int) -> np.ndarray:
    """Project continuous predicted state vectors [B, 8*G*G] onto valid binary grids."""
    batch = cont_states.shape[0]
    reshaped = cont_states.reshape(batch, len(PLANES), grid_size, grid_size)
    out = np.zeros_like(reshaped, dtype=np.uint8)
    for p in (0, 2, 3, 4, 5, 6):
        out[:, p] = (reshaped[:, p] >= 0.5).astype(np.uint8)
    agent_flat = reshaped[:, AGENT].reshape(batch, grid_size * grid_size)
    best_idx = np.argmax(agent_flat, axis=1)
    rows = best_idx // grid_size
    cols = best_idx % grid_size
    out[np.arange(batch), AGENT, rows, cols] = 1
    has_key_mean = reshaped[:, HAS_KEY].mean(axis=(1, 2)) >= 0.5
    out[:, HAS_KEY, :, :] = has_key_mean[:, None, None].astype(np.uint8)
    return out


class CopyStateBaseline:
    """Identity persistence baseline: s_hat_{t+1} = s_hat_t."""

    name = "copy-state"

    def predict_rollouts(
        self, initial_states: np.ndarray, actions: np.ndarray
    ) -> dict[str, Any]:
        started = time.perf_counter()
        n, horizon = actions.shape
        pred_states = np.repeat(initial_states[:, None, ...], horizon, axis=1).astype(np.uint8)
        pred_rewards = np.full((n, horizon), -0.01, dtype=np.float32)
        pred_dones = np.zeros((n, horizon), dtype=np.uint8)
        raw_conf = np.full((n, horizon), 0.5, dtype=np.float32)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return {
            "states": pred_states,
            "rewards": pred_rewards,
            "dones": pred_dones,
            "raw_confidences": raw_conf,
            "calibrated_confidences": raw_conf.copy(),
            "latency_ms_per_rollout": [elapsed_ms / max(1, n)],
            "provenance": SIMULATION_PROVENANCE,
            "source_type": SIMULATION_SOURCE_TYPE,
        }


class NaiveKinematicsBaseline:
    """Obstacle-blind agent motion baseline ignoring walls, doors, boxes, and terminals."""

    name = "naive-kinematics"

    def predict_rollouts(
        self, initial_states: np.ndarray, actions: np.ndarray
    ) -> dict[str, Any]:
        started = time.perf_counter()
        n, horizon = actions.shape
        grid_size = int(initial_states.shape[2])
        pred_states = np.zeros((n, horizon, len(PLANES), grid_size, grid_size), dtype=np.uint8)
        cur = initial_states.astype(np.uint8).copy()
        deltas = np.asarray(ACTION_DELTAS, dtype=np.int64)
        batch_idx = np.arange(n)

        for step in range(horizon):
            agent_flat = np.argmax(cur[:, AGENT].reshape(n, grid_size * grid_size), axis=1)
            ar = agent_flat // grid_size
            ac = agent_flat % grid_size
            act = actions[:, step].astype(np.int64)
            nr = np.clip(ar + deltas[act, 0], 0, grid_size - 1)
            nc = np.clip(ac + deltas[act, 1], 0, grid_size - 1)
            cur[:, AGENT, :, :] = 0
            cur[batch_idx, AGENT, nr, nc] = 1
            pred_states[:, step] = cur

        pred_rewards = np.full((n, horizon), -0.01, dtype=np.float32)
        pred_dones = np.zeros((n, horizon), dtype=np.uint8)
        raw_conf = np.full((n, horizon), 0.5, dtype=np.float32)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return {
            "states": pred_states,
            "rewards": pred_rewards,
            "dones": pred_dones,
            "raw_confidences": raw_conf,
            "calibrated_confidences": raw_conf.copy(),
            "latency_ms_per_rollout": [elapsed_ms / max(1, n)],
            "provenance": SIMULATION_PROVENANCE,
            "source_type": SIMULATION_SOURCE_TYPE,
        }


class LinearTransitionBaseline:
    """TRAIN-fitted ridge linear transition predictor rolled out autoregressively."""

    name = "linear-transition"

    def __init__(self, ridge_alpha: float = 10.0) -> None:
        self.ridge_alpha = float(ridge_alpha)
        self.weights: np.ndarray | None = None
        self.grid_size: int = 8

    def fit(
        self,
        train_states: np.ndarray,
        train_actions: np.ndarray,
        train_rewards: np.ndarray,
        train_dones: np.ndarray,
    ) -> LinearTransitionBaseline:
        n_traj, steps = train_actions.shape
        self.grid_size = int(train_states.shape[3])
        state_dim = len(PLANES) * self.grid_size * self.grid_size
        n_samples = n_traj * steps

        s_t = train_states[:, :-1].reshape(n_samples, state_dim).astype(np.float64)
        s_next = train_states[:, 1:].reshape(n_samples, state_dim).astype(np.float64)
        act_flat = train_actions.reshape(n_samples)
        act_onehot = np.eye(len(ACTIONS), dtype=np.float64)[act_flat]
        bias = np.ones((n_samples, 1), dtype=np.float64)
        x = np.concatenate([s_t, act_onehot, bias], axis=1)
        y = np.concatenate(
            [
                s_next,
                train_rewards.reshape(n_samples, 1).astype(np.float64),
                train_dones.reshape(n_samples, 1).astype(np.float64),
            ],
            axis=1,
        )

        xtx = x.T @ x
        reg = np.eye(x.shape[1], dtype=np.float64) * self.ridge_alpha
        reg[-1, -1] = 1e-6
        self.weights = np.linalg.solve(xtx + reg, x.T @ y)
        return self

    def predict_rollouts(
        self, initial_states: np.ndarray, actions: np.ndarray
    ) -> dict[str, Any]:
        if self.weights is None:
            raise RolloutEvalError(
                "LinearTransitionBaseline must be fitted on TRAIN before rollout"
            )
        started = time.perf_counter()
        n, horizon = actions.shape
        grid_size = int(initial_states.shape[2])
        state_dim = len(PLANES) * grid_size * grid_size

        pred_states = np.zeros((n, horizon, len(PLANES), grid_size, grid_size), dtype=np.uint8)
        pred_rewards = np.zeros((n, horizon), dtype=np.float32)
        pred_dones = np.zeros((n, horizon), dtype=np.uint8)
        raw_conf = np.zeros((n, horizon), dtype=np.float32)
        cur = initial_states.astype(np.uint8).copy()
        eye_act = np.eye(len(ACTIONS), dtype=np.float64)
        bias = np.ones((n, 1), dtype=np.float64)

        for step in range(horizon):
            x = np.concatenate(
                [cur.reshape(n, state_dim).astype(np.float64), eye_act[actions[:, step]], bias],
                axis=1,
            )
            y_hat = x @ self.weights
            cont_state = y_hat[:, :state_dim]
            cur = _project_continuous_state(cont_state, grid_size)
            pred_states[:, step] = cur
            pred_rewards[:, step] = y_hat[:, state_dim].astype(np.float32)
            done_prob = np.clip(y_hat[:, state_dim + 1], 0.0, 1.0)
            pred_dones[:, step] = (done_prob >= 0.5).astype(np.uint8)
            clipped_probs = np.clip(cont_state, 0.0, 1.0)
            certainty = np.where(cur.reshape(n, state_dim) > 0, clipped_probs, 1.0 - clipped_probs)
            raw_conf[:, step] = np.clip(certainty.mean(axis=1), 0.0, 1.0).astype(np.float32)

        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return {
            "states": pred_states,
            "rewards": pred_rewards,
            "dones": pred_dones,
            "raw_confidences": raw_conf,
            "calibrated_confidences": raw_conf.copy(),
            "latency_ms_per_rollout": [elapsed_ms / max(1, n)],
            "provenance": SIMULATION_PROVENANCE,
            "source_type": SIMULATION_SOURCE_TYPE,
        }


def compute_horizon_metrics(
    pred_bundle: dict[str, Any],
    true_states: np.ndarray,
    true_rewards: np.ndarray,
    true_dones: np.ndarray,
    *,
    horizons: tuple[int, ...] = DEFAULT_HORIZONS,
    seeds: list[int] | tuple[int, ...] = (1337, 2027, 31415),
    iterations: int = 1000,
) -> dict[str, Any]:
    """Compute multi-horizon accuracy, L1, object/cell error, legality, and calibration."""
    if pred_bundle.get("provenance") != SIMULATION_PROVENANCE:
        raise RolloutEvalError("rollout bundle missing provenance='simulation'")
    if pred_bundle.get("source_type") != SIMULATION_SOURCE_TYPE:
        raise RolloutEvalError("rollout bundle missing source_type='world_model_prediction'")

    pred_states = np.asarray(pred_bundle["states"], dtype=np.uint8)
    pred_rewards = np.asarray(pred_bundle["rewards"], dtype=np.float32)
    pred_dones = np.asarray(pred_bundle["dones"], dtype=np.uint8)
    raw_conf = np.asarray(pred_bundle["raw_confidences"], dtype=np.float32)
    cal_conf = np.asarray(pred_bundle.get("calibrated_confidences", raw_conf), dtype=np.float32)

    n = int(pred_states.shape[0])
    grid_size = int(pred_states.shape[3])
    object_planes = (KEY, LOCKED_DOOR, BOX, HAS_KEY)

    horizon_results: dict[str, Any] = {}
    exact_flags_by_h: dict[int, np.ndarray] = {}
    all_raw_scores: list[float] = []
    all_cal_scores: list[float] = []
    all_labels: list[int] = []

    for h in horizons:
        idx = h - 1
        ps = pred_states[:, idx]
        ts = true_states[:, h]
        exact_flags = np.all(ps == ts, axis=(1, 2, 3)).astype(np.int64)
        exact_flags_by_h[h] = exact_flags

        agent_pos_flags = np.all(ps[:, AGENT] == ts[:, AGENT], axis=(1, 2)).astype(np.float64)
        pred_agent = np.argmax(ps[:, AGENT].reshape(n, grid_size * grid_size), axis=1)
        true_agent = np.argmax(ts[:, AGENT].reshape(n, grid_size * grid_size), axis=1)
        agent_l1 = np.abs(pred_agent // grid_size - true_agent // grid_size) + np.abs(
            pred_agent % grid_size - true_agent % grid_size
        )

        obj_flags = np.all(ps[:, object_planes] == ts[:, object_planes], axis=(1, 2, 3))
        cell_err = np.mean(ps != ts, axis=(1, 2, 3))
        reward_mae = np.abs(pred_rewards[:, idx] - true_rewards[:, idx])
        done_acc = (pred_dones[:, idx] == true_dones[:, idx]).astype(np.float64)

        illegal_count = 0
        for item in ps:
            ok, _ = validate_state_invariants(item)
            if not ok:
                illegal_count += 1

        h_raw = [float(v) for v in raw_conf[:, idx].tolist()]
        h_cal = [float(v) for v in cal_conf[:, idx].tolist()]
        h_lbl = [int(v) for v in exact_flags.tolist()]
        all_raw_scores.extend(h_raw)
        all_cal_scores.extend(h_cal)
        all_labels.extend(h_lbl)

        h_raw_cal = calibration_metrics(h_raw, h_lbl)
        h_cal_cal = calibration_metrics(h_cal, h_lbl)
        ci_low, ci_high = bootstrap_ci(exact_flags, seeds=seeds, iterations=iterations)

        horizon_results[str(h)] = {
            "horizon": h,
            "exact_state_acc": float(exact_flags.mean()),
            "exact_state_acc_95ci": [ci_low, ci_high],
            "agent_pos_acc": float(agent_pos_flags.mean()),
            "agent_l1": float(agent_l1.mean()),
            "object_acc": float(obj_flags.mean()),
            "cell_error": float(cell_err.mean()),
            "reward_mae": float(reward_mae.mean()),
            "done_acc": float(done_acc.mean()),
            "illegal_state_rate": float(illegal_count / max(1, n)),
            "raw_ece": float(h_raw_cal["ece"]),
            "raw_brier": float(h_raw_cal["brier"]),
            "calibrated_ece": float(h_cal_cal["ece"]),
            "calibrated_brier": float(h_cal_cal["brier"]),
        }

    agg_raw = calibration_metrics(all_raw_scores, all_labels)
    agg_cal = calibration_metrics(all_cal_scores, all_labels)
    latencies = [float(v) for v in pred_bundle.get("latency_ms_per_rollout", [])]

    return {
        "provenance": SIMULATION_PROVENANCE,
        "source_type": SIMULATION_SOURCE_TYPE,
        "simulation_provenance_rate": 1.0,
        "trajectories": n,
        "horizons": horizon_results,
        "mean_horizon_exact_state_acc": float(
            statistics.mean(horizon_results[str(h)]["exact_state_acc"] for h in horizons)
        ),
        "aggregate_raw_ece": float(agg_raw["ece"]),
        "aggregate_raw_brier": float(agg_raw["brier"]),
        "aggregate_calibrated_ece": float(agg_cal["ece"]),
        "aggregate_calibrated_brier": float(agg_cal["brier"]),
        "median_rollout_ms": float(statistics.median(latencies)) if latencies else 0.0,
        "p95_rollout_ms": float(_percentile(latencies, 0.95)) if latencies else 0.0,
        "_exact_flags_by_h": exact_flags_by_h,
    }


def _strip_internal(metrics_dict: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in metrics_dict.items() if not k.startswith("_")}


def _check_model_gates(
    model_metrics: dict[str, Any],
    baseline_metrics: dict[str, dict[str, Any]],
    *,
    horizons: tuple[int, ...],
    seeds: list[int] | tuple[int, ...],
    iterations: int,
    checkpoint_verified: bool,
) -> dict[str, Any]:
    paired_vs_baselines: dict[str, dict[str, Any]] = {}
    beats_all_baselines = True
    min_paired_ci_low = 1.0

    for h in horizons:
        h_key = str(h)
        m_flags = model_metrics["_exact_flags_by_h"][h]
        m_acc = float(model_metrics["horizons"][h_key]["exact_state_acc"])
        m_err = float(model_metrics["horizons"][h_key]["cell_error"])

        per_base: dict[str, Any] = {}
        best_base_name = max(
            baseline_metrics,
            key=lambda b: float(baseline_metrics[b]["horizons"][h_key]["exact_state_acc"]),
        )
        for b_name, b_metrics in baseline_metrics.items():
            b_flags = b_metrics["_exact_flags_by_h"][h]
            b_acc = float(b_metrics["horizons"][h_key]["exact_state_acc"])
            b_err = float(b_metrics["horizons"][h_key]["cell_error"])
            ci_low, ci_high = paired_bootstrap_delta_ci(
                m_flags, b_flags, seeds=seeds, iterations=iterations
            )
            beats_acc = ci_low > 0.0 and m_acc > b_acc
            beats_err = m_err < b_err
            if not (beats_acc and beats_err):
                beats_all_baselines = False
            min_paired_ci_low = min(min_paired_ci_low, ci_low)
            per_base[b_name] = {
                "delta_exact_state_acc": float(m_acc - b_acc),
                "paired_95ci": [ci_low, ci_high],
                "delta_cell_error": float(m_err - b_err),
                "beats_acc_ci": bool(beats_acc),
                "beats_cell_error": bool(beats_err),
            }
        per_base["best_baseline"] = best_base_name
        paired_vs_baselines[h_key] = per_base

    acc_1 = float(model_metrics["horizons"]["1"]["exact_state_acc"])
    acc_10 = float(model_metrics["horizons"]["10"]["exact_state_acc"])
    illegal_1 = float(model_metrics["horizons"]["1"]["illegal_state_rate"])
    prov_ok = float(model_metrics["simulation_provenance_rate"]) == 1.0

    gate_1_beats_baselines = bool(beats_all_baselines)
    gate_2_thresholds = bool(acc_1 >= 0.95 and acc_10 >= 0.80 and illegal_1 < 0.01)
    gate_4_provenance = bool(prov_ok and checkpoint_verified)

    return {
        "paired_vs_baselines": paired_vs_baselines,
        "min_paired_ci_low": float(min_paired_ci_low),
        "gates": {
            "beats_all_baselines_every_horizon": gate_1_beats_baselines,
            "exact_state_acc_1_ge_0_95": bool(acc_1 >= 0.95),
            "exact_state_acc_10_ge_0_80": bool(acc_10 >= 0.80),
            "illegal_state_rate_1_lt_0_01": bool(illegal_1 < 0.01),
            "thresholds_passed": gate_2_thresholds,
            "simulation_provenance_and_checksum_verified": gate_4_provenance,
            "all_passed": bool(gate_1_beats_baselines and gate_2_thresholds and gate_4_provenance),
        },
    }


def evaluate_world_rollouts(
    config_path: Path,
    root: Path,
    *,
    jepa_config_path: Path | None = None,
    horizons: tuple[int, ...] = DEFAULT_HORIZONS,
    split: str = "validation",
    require_real_checkpoints: bool = False,
) -> dict[str, Any]:
    """Evaluate empirical baselines and trained world model(s) across rollout horizons."""
    if split not in {"validation", "test"}:
        raise RolloutEvalError(f"evaluation split must be 'validation' or 'test', got {split!r}")
    if not horizons or any(int(h) < 1 for h in horizons):
        raise RolloutEvalError("horizons must be positive integers")

    sorted_horizons = tuple(sorted(int(h) for h in horizons))
    max_h = max(sorted_horizons)
    config = load_world_config(config_path)
    dataset_status = verify_gridworld_dataset(config_path, root)

    data_dir = root / str(config.get("data_dir", "data/world/gridworld-v1"))
    train_split = load_gridworld_split(data_dir, "train")
    eval_split_name = "validation_eval" if split == "validation" else "test"
    eval_split = load_gridworld_split(data_dir, eval_split_name)

    if max_h > int(eval_split["actions"].shape[1]):
        raise RolloutEvalError(
            f"max horizon {max_h} exceeds recorded trajectory length "
            f"{eval_split['actions'].shape[1]}"
        )

    seeds = [int(s) for s in config.get("bootstrap_seeds", [1337, 2027, 31415])]
    iterations = int(config.get("bootstrap_iterations", 1000))

    initial_states = eval_split["states"][:, 0]
    actions = eval_split["actions"][:, :max_h]
    true_states = eval_split["states"][:, : max_h + 1]
    true_rewards = eval_split["rewards"][:, :max_h]
    true_dones = eval_split["dones"][:, :max_h]

    baselines: dict[str, Any] = {
        "copy-state": CopyStateBaseline(),
        "naive-kinematics": NaiveKinematicsBaseline(),
        "linear-transition": LinearTransitionBaseline().fit(
            train_split["states"],
            train_split["actions"],
            train_split["rewards"],
            train_split["dones"],
        ),
    }

    baseline_internal: dict[str, dict[str, Any]] = {}
    for name, baseline in baselines.items():
        bundle = baseline.predict_rollouts(initial_states, actions)
        baseline_internal[name] = compute_horizon_metrics(
            bundle,
            true_states,
            true_rewards,
            true_dones,
            horizons=sorted_horizons,
            seeds=seeds,
            iterations=iterations,
        )

    models_report: dict[str, Any] = {}
    model_configs: list[tuple[str, Path]] = [(str(config["id"]), config_path)]
    if jepa_config_path is not None:
        jepa_cfg = load_world_config(jepa_config_path)
        model_configs.append((str(jepa_cfg["id"]), jepa_config_path))

    from hai.world.simulator import WorldModelSimulator

    for model_id, cfg_path in model_configs:
        cfg = load_world_config(cfg_path)
        artifact_dir = root / str(cfg["output_dir"])
        ckpt_path = artifact_dir / "checkpoint.pt"
        if not ckpt_path.is_file():
            if require_real_checkpoints:
                raise RolloutEvalError(
                    f"require_real_checkpoints=True missing checkpoint: {ckpt_path}"
                )
            continue

        sim = WorldModelSimulator.load(artifact_dir)
        if sim.dataset_manifest_sha256 and (
            sim.dataset_manifest_sha256 != dataset_status["manifest_sha256"]
        ):
            raise RolloutEvalError(
                f"checkpoint {model_id} manifest SHA-256 mismatch with current gridworld-v1"
            )

        bundle = sim.rollout_batch(initial_states, actions)
        m_internal = compute_horizon_metrics(
            bundle,
            true_states,
            true_rewards,
            true_dones,
            horizons=sorted_horizons,
            seeds=seeds,
            iterations=iterations,
        )
        gate_info = _check_model_gates(
            m_internal,
            baseline_internal,
            horizons=sorted_horizons,
            seeds=seeds,
            iterations=iterations,
            checkpoint_verified=bool(sim.checkpoint_sha256),
        )
        models_report[model_id] = {
            **_strip_internal(m_internal),
            **gate_info,
            "architecture": sim.architecture,
            "parameter_count": sim.parameter_count,
            "checkpoint_sha256": sim.checkpoint_sha256,
            "calibrator_sha256": sim.calibrator_sha256,
            "peak_memory_bytes": int(bundle.get("peak_memory_bytes", 0)),
            "device": str(bundle.get("device", "cpu")),
        }

    if require_real_checkpoints and str(config["id"]) not in models_report:
        raise RolloutEvalError(
            f"primary world model {config['id']} was not evaluated under require_real_checkpoints"
        )

    retained_variant = str(config["id"]) if str(config["id"]) in models_report else None
    jepa_id = (
        str(load_world_config(jepa_config_path)["id"]) if jepa_config_path is not None else None
    )
    if retained_variant and jepa_id and jepa_id in models_report:
        prim = models_report[retained_variant]
        jepa = models_report[jepa_id]
        prim_10 = float(prim["horizons"]["10"]["exact_state_acc"])
        jepa_10 = float(jepa["horizons"]["10"]["exact_state_acc"])
        prim_mean = float(prim["mean_horizon_exact_state_acc"])
        jepa_mean = float(jepa["mean_horizon_exact_state_acc"])
        # Retain JEPA only if it beats or matches primary on H=10 and mean rollout accuracy
        if jepa_10 > prim_10 and jepa_mean >= prim_mean:
            retained_variant = jepa_id

    report = {
        "schema_version": 1,
        "dataset_id": dataset_status["dataset_id"],
        "dataset_manifest_sha256": dataset_status["manifest_sha256"],
        "source_overlap_with_train": dataset_status["source_overlap_with_train"],
        "split": split,
        "evaluated_partition": eval_split_name,
        "eval_split_sha256": eval_split["split_sha256"],
        "horizons": list(sorted_horizons),
        "bootstrap_seeds": seeds,
        "bootstrap_iterations": iterations,
        "provenance": SIMULATION_PROVENANCE,
        "source_type": SIMULATION_SOURCE_TYPE,
        "baselines": {name: _strip_internal(val) for name, val in baseline_internal.items()},
        "models": models_report,
        "retained_variant": retained_variant,
        "retained_gates_passed": (
            bool(models_report[retained_variant]["gates"]["all_passed"])
            if retained_variant and retained_variant in models_report
            else False
        ),
    }

    report_path = root / "artifacts" / "world" / f"rollout-eval-{split}.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    report["report_path"] = str(report_path)
    report["report_sha256"] = write_sha256_sidecar(report_path)
    return report
