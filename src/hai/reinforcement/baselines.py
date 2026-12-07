from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from hai.calibration.engine import load_calibrator_artifact
from hai.common.checkpoints import sidecar_sha256_path, write_sha256_sidecar
from hai.data.pipeline import sha256_file
from hai.evaluation.benchmark import _read_records
from hai.evaluation.multimodal_benchmark import (
    load_multimodal_benchmark_config,
    read_multimodal_split,
)
from hai.evaluation.multimodal_system import _resolve_calibrated_confidence
from hai.experts.protocol import ExpertAdapter, all_experts
from hai.reinforcement.env import (
    EXPERT_ORDER,
    FEATURE_DIM,
    ReinforcementError,
    compute_episode_reward,
    extract_standardized_input,
)
from hai.routing.router import (
    _DEFAULT_EXPERT_COSTS,
    _MULTIMODAL_FEATURE_ORDER,
    _vectorize_features,
    extract_multimodal_features,
)
from hai.verification.layer import evidence_hierarchy_consensus, verify_inference_result


def verify_sha256_sidecar(path: Path) -> str:
    """Verify `<path>.sha256` sidecar strictly before deserializing an artifact."""
    if not path.is_file():
        raise ReinforcementError(f"artifact does not exist: {path}")
    sidecar = sidecar_sha256_path(path)
    if not sidecar.is_file():
        raise ReinforcementError(f"artifact SHA-256 sidecar missing: {sidecar}")
    tokens = sidecar.read_text(encoding="utf-8").strip().split()
    if not tokens:
        raise ReinforcementError(f"artifact SHA-256 sidecar is empty: {sidecar}")
    expected = tokens[0].lower()
    actual = sha256_file(path)
    if actual != expected:
        raise ReinforcementError(
            f"artifact SHA-256 mismatch for {path}: expected {expected}, got {actual}"
        )
    return actual


def load_benchmark_and_calibrators(
    cfg: dict[str, Any],
    root: Path,
    *,
    experts: dict[str, ExpertAdapter] | None = None,
    core_calibrator: dict[str, Any] | None = None,
    multimodal_calibrator: dict[str, Any] | None = None,
    require_real_checkpoints: bool = False,
) -> dict[str, Any]:
    """Load frozen multimodal benchmark manifest, calibrators, and specialist pool."""
    bench_cfg = load_multimodal_benchmark_config(root / cfg["benchmark_config"])
    manifest_path = root / bench_cfg["output_dir"] / "manifest.json"
    if not manifest_path.is_file():
        raise ReinforcementError(f"multimodal benchmark manifest missing: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    train_records = read_multimodal_split(root, manifest, "train")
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
            require_real_checkpoints=require_real_checkpoints,
        )

    core_cal_path = root / cfg.get(
        "core_calibrator_artifact", "artifacts/calibration/calibrator-v3.json"
    )
    resolved_core_cal = core_calibrator
    core_cal_sha = None
    if resolved_core_cal is None and core_cal_path.is_file():
        resolved_core_cal = load_calibrator_artifact(core_cal_path)
    if core_cal_path.is_file():
        core_cal_sha = sha256_file(core_cal_path)

    mm_cal_path = root / cfg.get(
        "multimodal_calibrator_artifact", "artifacts/calibration/calibrator-v4.json"
    )
    resolved_mm_cal = multimodal_calibrator
    mm_cal_sha = None
    if resolved_mm_cal is None and mm_cal_path.is_file():
        resolved_mm_cal = load_calibrator_artifact(mm_cal_path)
    if mm_cal_path.is_file():
        mm_cal_sha = sha256_file(mm_cal_path)

    return {
        "bench_cfg": bench_cfg,
        "manifest_path": manifest_path,
        "manifest_sha256": sha256_file(manifest_path),
        "manifest": manifest,
        "train_records": train_records,
        "experts": pool,
        "core_calibrator": resolved_core_cal,
        "core_calibrator_sha256": core_cal_sha,
        "multimodal_calibrator": resolved_mm_cal,
        "multimodal_calibrator_sha256": mm_cal_sha,
    }


def fit_feature_stats(records: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
    """Compute standardization mean and std strictly from TRAIN raw prompt features."""
    if not records:
        raise ReinforcementError("cannot fit feature statistics on empty records")
    raw_vecs = np.stack(
        [
            _vectorize_features(extract_multimodal_features(rec), _MULTIMODAL_FEATURE_ORDER)[1:]
            for rec in records
        ],
        axis=0,
    )
    feat_mean = np.mean(raw_vecs, axis=0)
    feat_std = np.maximum(np.std(raw_vecs, axis=0), 0.1)
    return feat_mean.astype(np.float64), feat_std.astype(np.float64)


def save_feature_stats(
    feature_mean: np.ndarray,
    feature_std: np.ndarray,
    path: Path,
    *,
    train_split_sha256: str | None = None,
) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "schema_version": "1.0",
        "feature_order": list(_MULTIMODAL_FEATURE_ORDER[1:]),
        "feature_mean": [float(v) for v in feature_mean],
        "feature_std": [float(v) for v in feature_std],
        "leakage_free": True,
    }
    if train_split_sha256 is not None:
        payload["train_split_sha256"] = train_split_sha256
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return write_sha256_sidecar(path)


def load_feature_stats(path: Path) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    verify_sha256_sidecar(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    mean = np.asarray(data["feature_mean"], dtype=np.float64)
    std = np.maximum(np.asarray(data["feature_std"], dtype=np.float64), 0.1)
    if mean.shape != (FEATURE_DIM,) or std.shape != (FEATURE_DIM,):
        raise ReinforcementError(f"feature stats shape mismatch in {path}")
    return mean, std, data


def build_orchestration_cache(
    cfg: dict[str, Any],
    root: Path,
    *,
    split: str = "train",
    experts: dict[str, ExpertAdapter] | None = None,
    core_calibrator: dict[str, Any] | None = None,
    multimodal_calibrator: dict[str, Any] | None = None,
    require_real_checkpoints: bool = False,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Run all frozen specialists once on TRAIN and cache deterministic verified outcomes."""
    if split != "train":
        raise ReinforcementError("orchestration caching is strictly restricted to split='train'")

    ctx = load_benchmark_and_calibrators(
        cfg,
        root,
        experts=experts,
        core_calibrator=core_calibrator,
        multimodal_calibrator=multimodal_calibrator,
        require_real_checkpoints=require_real_checkpoints,
    )
    manifest = ctx["manifest"]
    train_records = ctx["train_records"]
    train_sha = str(manifest["splits"]["train"]["sha256"])
    pool = ctx["experts"]

    out_dir = root / cfg["output_dir"]
    cache_path = out_dir / "cache-train.jsonl"
    stats_path = out_dir / "feature_stats.json"

    if (
        not overwrite
        and cache_path.is_file()
        and sidecar_sha256_path(cache_path).is_file()
        and stats_path.is_file()
        and sidecar_sha256_path(stats_path).is_file()
    ):
        _, _, stats_meta = load_feature_stats(stats_path)
        if stats_meta.get("train_split_sha256") == train_sha:
            cache_sha = verify_sha256_sidecar(cache_path)
            return {
                "cache_path": str(cache_path),
                "cache_sha256": cache_sha,
                "feature_stats_path": str(stats_path),
                "feature_stats_sha256": sha256_file(stats_path),
                "records": len(train_records),
                "reused": True,
            }

    feat_mean, feat_std = fit_feature_stats(train_records)
    ood_limit = float(cfg["ood_z_threshold"])

    out_dir.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for rec in train_records:
        prompt = str(rec["prompt"])
        z_clipped, ood_score, is_shielded = extract_standardized_input(
            prompt, feat_mean, feat_std, ood_z_threshold=ood_limit
        )
        expert_outcomes: dict[str, dict[str, Any]] = {}
        for eid in EXPERT_ORDER:
            adapter = pool.get(eid)
            if adapter is None:
                expert_outcomes[eid] = {
                    "status": "not_applicable",
                    "model_version": "unavailable",
                    "answer": None,
                    "raw_confidence": None,
                    "calibrated_confidence": 0.0,
                    "verify_status": "not_applicable",
                    "verify_strength": "none",
                    "active_parameters": 0,
                    "latency_ms": 0.0,
                    "is_correct": False,
                }
                continue
            try:
                res = adapter.answer(rec["id"], prompt)
                chk = verify_inference_result(prompt, res)
                cal_conf = _resolve_calibrated_confidence(
                    eid, res, chk, ctx["core_calibrator"], ctx["multimodal_calibrator"]
                )
                is_ok = (
                    not bool(rec.get("corrupt", False))
                    and res.status == "ok"
                    and res.answer == rec["answer"]
                    and chk.status != "rejected"
                )
                expert_outcomes[eid] = {
                    "status": res.status,
                    "model_version": res.model_version,
                    "answer": res.answer,
                    "raw_confidence": (
                        float(res.raw_confidence) if res.raw_confidence is not None else None
                    ),
                    "calibrated_confidence": float(cal_conf),
                    "verify_status": chk.status,
                    "verify_strength": chk.strength,
                    "active_parameters": int(res.metadata.get("active_parameters", 0)),
                    "latency_ms": float(res.latency_ms) if res.latency_ms is not None else None,
                    "is_correct": bool(is_ok),
                }
            except Exception:
                expert_outcomes[eid] = {
                    "status": "error",
                    "model_version": "error-fallback",
                    "answer": None,
                    "raw_confidence": None,
                    "calibrated_confidence": 0.0,
                    "verify_status": "not_applicable",
                    "verify_strength": "none",
                    "active_parameters": 0,
                    "latency_ms": None,
                    "is_correct": False,
                }

        row = {
            "id": rec["id"],
            "task_family": rec.get("task_family", "unknown"),
            "answer": rec.get("answer"),
            "corrupt": bool(rec.get("corrupt", False)),
            "relevant_experts": list(rec.get("relevant_experts", [])),
            "z_clipped": [float(v) for v in z_clipped.tolist()],
            "ood_score": float(ood_score),
            "is_shielded": bool(is_shielded),
            "expert_outcomes": expert_outcomes,
        }
        lines.append(json.dumps(row, sort_keys=True) + "\n")

    cache_path.write_text("".join(lines), encoding="utf-8")
    cache_sha = write_sha256_sidecar(cache_path)
    stats_sha = save_feature_stats(
        feat_mean, feat_std, stats_path, train_split_sha256=train_sha
    )
    return {
        "cache_path": str(cache_path),
        "cache_sha256": cache_sha,
        "feature_stats_path": str(stats_path),
        "feature_stats_sha256": stats_sha,
        "records": len(lines),
        "reused": False,
    }


def load_orchestration_cache(
    cache_dir: Path,
) -> tuple[list[dict[str, Any]], np.ndarray, np.ndarray, dict[str, Any]]:
    cache_path = cache_dir / "cache-train.jsonl"
    stats_path = cache_dir / "feature_stats.json"
    verify_sha256_sidecar(cache_path)
    feat_mean, feat_std, stats_meta = load_feature_stats(stats_path)
    rows: list[dict[str, Any]] = []
    with cache_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped:
                rows.append(json.loads(stripped))
    return rows, feat_mean, feat_std, stats_meta


def _select_xgboost_experts(
    probs: dict[str, float],
    expert_costs: dict[str, float],
    *,
    confidence_threshold: float,
    cost_weight: float,
    runner_up_margin: float,
    available_experts: set[str] | None = None,
) -> tuple[list[str], dict[str, float]]:
    utilities: dict[str, float] = {}
    for eid, prob in probs.items():
        if available_experts is not None and eid not in available_experts:
            continue
        utilities[eid] = float(prob) - float(cost_weight) * float(expert_costs.get(eid, 0.5))
    if not utilities:
        return [], utilities
    ranked = sorted(utilities, key=lambda eid: (-utilities[eid], expert_costs.get(eid, 0.5), eid))
    best_eid = ranked[0]
    if float(probs[best_eid]) < float(confidence_threshold):
        return [], utilities
    selected = [best_eid]
    if float(runner_up_margin) > 0.0:
        for candidate in ranked[1:]:
            if (
                float(probs[candidate]) >= float(confidence_threshold)
                and (utilities[best_eid] - utilities[candidate]) <= float(runner_up_margin)
            ):
                selected.append(candidate)
                break
    return selected, utilities


def train_xgboost_router(
    cfg: dict[str, Any],
    root: Path,
    *,
    train_cache_rows: list[dict[str, Any]],
    feature_mean: np.ndarray,
    feature_std: np.ndarray,
    val_eval_records: list[dict[str, Any]],
    experts: dict[str, ExpertAdapter],
    core_calibrator: dict[str, Any] | None,
    multimodal_calibrator: dict[str, Any] | None,
    train_split_sha256: str,
    val_live_cache: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Train fair multi-label XGBoost router on TRAIN and tune strictly on validation_eval."""
    import xgboost as xgb

    x_train = np.stack(
        [np.asarray(row["z_clipped"], dtype=np.float32) for row in train_cache_rows],
        axis=0,
    )
    xgb_models: dict[str, dict[str, Any]] = {}
    train_acc: dict[str, float] = {}
    n_est = int(cfg["xgb_n_estimators"])
    max_depth = int(cfg["xgb_max_depth"])
    lr = float(cfg["xgb_learning_rate"])
    seed = int(cfg["xgb_seed"])

    for eid in EXPERT_ORDER:
        y = np.array(
            [
                1 if row["expert_outcomes"].get(eid, {}).get("is_correct", False) else 0
                for row in train_cache_rows
            ],
            dtype=np.int32,
        )
        train_acc[eid] = float(np.mean(y)) if len(y) else 0.0
        if len(set(y.tolist())) <= 1:
            xgb_models[eid] = {"constant_prob": float(np.mean(y)) if len(y) else 0.0}
        else:
            clf = xgb.XGBClassifier(
                n_estimators=n_est,
                max_depth=max_depth,
                learning_rate=lr,
                random_state=seed,
                eval_metric="logloss",
                n_jobs=1,
            )
            clf.fit(x_train, y)
            xgb_models[eid] = {"model_json": clf.get_booster().save_raw("json").decode("utf-8")}

    # Precompute validation_eval inputs and expert responses once for fair threshold tuning
    ood_limit = float(cfg["ood_z_threshold"])
    cost_weight = float(cfg["cost_weight"])
    consensus_thresh = float(cfg["consensus_confidence_threshold"])
    expert_costs = dict(_DEFAULT_EXPERT_COSTS)

    boosters: dict[str, xgb.Booster | float] = {}
    for eid, spec in xgb_models.items():
        if "constant_prob" in spec:
            boosters[eid] = float(spec["constant_prob"])
        else:
            booster = xgb.Booster()
            booster.load_model(bytearray(str(spec["model_json"]).encode("utf-8")))
            boosters[eid] = booster

    val_probs: list[tuple[bool, dict[str, float]]] = []
    for rec in val_eval_records:
        z_clipped, _, is_shielded = extract_standardized_input(
            str(rec["prompt"]), feature_mean, feature_std, ood_z_threshold=ood_limit
        )
        if is_shielded:
            val_probs.append((True, {}))
            continue
        dmat = xgb.DMatrix(z_clipped.reshape(1, -1))
        probs: dict[str, float] = {}
        for eid in EXPERT_ORDER:
            if eid not in experts:
                continue
            model_obj = boosters[eid]
            if isinstance(model_obj, float):
                probs[eid] = model_obj
            else:
                probs[eid] = float(model_obj.predict(dmat)[0])
        val_probs.append((False, probs))

    # Build/reuse live expert outputs on validation_eval once for deterministic grid search
    if val_live_cache is None:
        val_live_cache = []
        for rec in val_eval_records:
            per_exp: dict[str, tuple[Any, Any, float, bool]] = {}
            for eid in EXPERT_ORDER:
                if eid not in experts:
                    continue
                try:
                    res = experts[eid].answer(rec["id"], rec["prompt"])
                    chk = verify_inference_result(rec["prompt"], res)
                    cal_conf = _resolve_calibrated_confidence(
                        eid, res, chk, core_calibrator, multimodal_calibrator
                    )
                    per_exp[eid] = (res, chk, float(cal_conf), res.status == "error")
                except Exception:
                    per_exp[eid] = (None, None, 0.0, True)
            val_live_cache.append(per_exp)

    best_score = float("-inf")
    best_thresh = float(cfg["confidence_threshold_grid"][0])
    best_margin = float(cfg["runner_up_margin_grid"][0])
    grid_results: list[dict[str, Any]] = []

    for thresh in [float(v) for v in cfg["confidence_threshold_grid"]]:
        for margin in [float(v) for v in cfg["runner_up_margin_grid"]]:
            rewards: list[float] = []
            for rec, (is_shielded, probs), cached in zip(
                val_eval_records, val_probs, val_live_cache, strict=True
            ):
                is_corrupt = bool(rec.get("corrupt", False))
                if is_shielded:
                    selected: list[str] = []
                else:
                    selected, _ = _select_xgboost_experts(
                        probs,
                        expert_costs,
                        confidence_threshold=thresh,
                        cost_weight=cost_weight,
                        runner_up_margin=margin,
                        available_experts=set(experts),
                    )
                if not selected:
                    r = compute_episode_reward(
                        "abstain", "none", False, is_corrupt, [], expert_costs, cfg
                    )
                    rewards.append(r)
                    continue

                candidates = []
                had_error = False
                for eid in selected:
                    res, chk, cal_conf, is_err = cached[eid]
                    if is_err or res is None or chk is None:
                        had_error = True
                    else:
                        candidates.append((res, chk, cal_conf))

                decision = evidence_hierarchy_consensus(
                    candidates,
                    confidence_threshold=consensus_thresh,
                    preserve_formalized_confidence=True,
                )
                final_status = str(decision["status"])
                if final_status in {"abstain", "conflict"} and had_error:
                    final_status = "error"
                is_correct = (
                    not is_corrupt
                    and final_status in {"verified", "calibrated"}
                    and decision["answer"] == rec["answer"]
                )
                rewards.append(
                    compute_episode_reward(
                        final_status,
                        str(decision["strength"]),
                        is_correct,
                        is_corrupt,
                        selected,
                        expert_costs,
                        cfg,
                    )
                )
            mean_r = float(np.mean(rewards)) if rewards else 0.0
            grid_results.append(
                {
                    "confidence_threshold": thresh,
                    "runner_up_margin": margin,
                    "validation_mean_reward": mean_r,
                }
            )
            if mean_r > best_score:
                best_score = mean_r
                best_thresh = thresh
                best_margin = margin

    xgb_dir = root / cfg["xgb_output_dir"]
    xgb_dir.mkdir(parents=True, exist_ok=True)
    artifact = {
        "schema_version": "1.0",
        "router_id": "xgboost-router-v1",
        "mode": "multimodal",
        "feature_order": list(_MULTIMODAL_FEATURE_ORDER[1:]),
        "feature_mean": [float(v) for v in feature_mean],
        "feature_std": [float(v) for v in feature_std],
        "expert_models": xgb_models,
        "expert_costs": {eid: float(expert_costs.get(eid, 0.5)) for eid in EXPERT_ORDER},
        "expert_train_accuracy": train_acc,
        "confidence_threshold": best_thresh,
        "runner_up_margin": best_margin,
        "cost_weight": cost_weight,
        "ood_z_threshold": ood_limit,
        "train_split_sha256": train_split_sha256,
        "leakage_free": True,
    }
    art_path = xgb_dir / "xgb_router.json"
    art_path.write_text(json.dumps(artifact, indent=2, sort_keys=True), encoding="utf-8")
    art_sha = write_sha256_sidecar(art_path)

    metadata = {
        "router_id": "xgboost-router-v1",
        "train_records": len(train_cache_rows),
        "validation_records": len(val_eval_records),
        "selected_confidence_threshold": best_thresh,
        "selected_runner_up_margin": best_margin,
        "validation_mean_reward": best_score,
        "tuning_grid": grid_results,
        "xgb_router_sha256": art_sha,
        "train_split_sha256": train_split_sha256,
        "leakage_free": True,
    }
    (xgb_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8"
    )
    return {
        "router_id": "xgboost-router-v1",
        "artifact_dir": str(xgb_dir),
        "xgb_router_sha256": art_sha,
        "selected_confidence_threshold": best_thresh,
        "selected_runner_up_margin": best_margin,
        "validation_mean_reward": best_score,
        "leakage_free": True,
    }


def load_xgboost_router(xgb_dir: Path) -> dict[str, Any]:
    """Verify SHA-256 sidecar and lazily reconstruct XGBoost boosters from JSON."""
    import xgboost as xgb

    art_path = xgb_dir / "xgb_router.json"
    verify_sha256_sidecar(art_path)
    artifact = json.loads(art_path.read_text(encoding="utf-8"))
    boosters: dict[str, xgb.Booster | float] = {}
    for eid, spec in artifact["expert_models"].items():
        if "constant_prob" in spec:
            boosters[eid] = float(spec["constant_prob"])
        else:
            booster = xgb.Booster()
            booster.load_model(bytearray(str(spec["model_json"]).encode("utf-8")))
            boosters[eid] = booster
    artifact["_loaded_boosters"] = boosters
    return artifact


def route_with_xgboost(
    artifact: dict[str, Any],
    prompt: str,
    *,
    available_experts: set[str] | None = None,
) -> dict[str, Any]:
    """Route a single raw prompt using leakage-free XGBoost boosters and OOD shielding."""
    import xgboost as xgb

    mean = np.asarray(artifact["feature_mean"], dtype=np.float64)
    std = np.asarray(artifact["feature_std"], dtype=np.float64)
    ood_limit = float(artifact.get("ood_z_threshold", 12.0))
    z_clipped, ood_score, is_shielded = extract_standardized_input(
        prompt, mean, std, ood_z_threshold=ood_limit
    )
    if is_shielded:
        return {
            "selected_expert": "abstain",
            "selected_experts": [],
            "confidence": 0.0,
            "ood_score": ood_score,
            "reason": "shielded_ood_or_malformed",
            "probabilities": {},
            "utilities": {},
        }

    boosters = artifact.get("_loaded_boosters")
    if boosters is None:
        raise ReinforcementError(
            "XGBoost artifact missing _loaded_boosters; use load_xgboost_router"
        )

    dmat = xgb.DMatrix(z_clipped.reshape(1, -1))
    probs: dict[str, float] = {}
    for eid, model_obj in boosters.items():
        if available_experts is not None and eid not in available_experts:
            continue
        if isinstance(model_obj, float):
            probs[eid] = model_obj
        else:
            probs[eid] = float(model_obj.predict(dmat)[0])

    costs = {k: float(v) for k, v in artifact.get("expert_costs", _DEFAULT_EXPERT_COSTS).items()}
    selected, utilities = _select_xgboost_experts(
        probs,
        costs,
        confidence_threshold=float(artifact.get("confidence_threshold", 0.20)),
        cost_weight=float(artifact.get("cost_weight", 0.15)),
        runner_up_margin=float(artifact.get("runner_up_margin", 0.0)),
        available_experts=available_experts,
    )
    if not selected:
        best_prob = max(probs.values()) if probs else 0.0
        return {
            "selected_expert": "abstain",
            "selected_experts": [],
            "confidence": best_prob,
            "ood_score": ood_score,
            "probabilities": probs,
            "utilities": utilities,
        }
    best_eid = selected[0]
    return {
        "selected_expert": best_eid,
        "selected_experts": selected,
        "confidence": probs[best_eid],
        "ood_score": ood_score,
        "probabilities": probs,
        "utilities": utilities,
    }
