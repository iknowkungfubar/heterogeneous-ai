from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from hai.data.pipeline import sha256_file
from hai.evaluation.benchmark import _manifest_path, _read_records, load_benchmark_config
from hai.experts.protocol import ExpertAdapter, core_experts


class RouterError(ValueError):
    """Raised when router artifacts or inputs violate the routing contract."""


_DEFAULT_EXPERT_COSTS: dict[str, float] = {
    "symbolic": 0.05,
    "wtable-lm": 0.10,
    "neuro-symbolic": 0.25,
    "mamba2-ssd": 0.40,
    "hybrid-8-1": 0.50,
    "transformer-mla": 0.65,
}

_FEATURE_ORDER: tuple[str, ...] = (
    "bias",
    "input_length_norm",
    "word_count_norm",
    "digit_count_norm",
    "digit_ratio",
    "contains_numbers",
    "contains_equation",
    "contains_inequality",
    "contains_arithmetic_ops",
    "contains_boolean_keywords",
    "contains_graph_syntax",
    "contains_sequence_marker",
    "contains_unit_syntax",
    "contains_date_syntax",
    "contains_story_markers",
    "contains_question_mark",
    "sentence_count_norm",
)


def load_router_config(path: Path) -> dict[str, Any]:
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or config.get("id") not in {
        "router-v1",
        "router-v2",
        "router-v3",
    }:
        raise RouterError("router config must declare router-v1, router-v2, or router-v3")
    config.setdefault("confidence_threshold", 0.55)
    config.setdefault("cost_weight", 0.15)
    config.setdefault("ood_z_threshold", 6.0)
    return config


def extract_features(record_or_prompt: dict[str, Any] | str) -> dict[str, float]:
    """Extract strictly leakage-free prompt features (never reads record['category'])."""
    prompt = (
        str(record_or_prompt.get("prompt", ""))
        if isinstance(record_or_prompt, dict)
        else str(record_or_prompt)
    )
    lower = prompt.lower().strip()
    words = re.findall(r"[a-z0-9_'-]+", lower)
    length = len(prompt)
    digits = sum(ch.isdigit() for ch in prompt)
    word_count = len(words)
    sentences = [s for s in re.split(r"[.!?]+", prompt) if s.strip()]

    has_bool = float(
        bool(re.search(r"\b(true|false)\b", lower))
        and bool(re.search(r"\b(and|or|not)\b", lower))
    )
    has_graph = float(
        lower.startswith("edges:")
        or (lower.startswith("path ") and " via " in lower)
        or "->" in prompt
    )
    has_unit = float(
        bool(
            re.search(
                r"\b(meter|meters|kilometer|kilometers|km|cm|kg|kilogram|kilograms|gram|grams|hour|hours|minute|minutes|centimeter|centimeters|second|seconds)\b",
                lower,
            )
        )
    )
    has_date = float(bool(re.search(r"\b\d{4}-\d{2}-\d{2}\b", prompt)))
    has_story = float("story:" in lower and "options:" in lower)
    has_arith_ops = float(
        any(op in prompt for op in ("+", "*", "/")) or bool(re.search(r"\d\s*-\s*\d", prompt))
    )

    return {
        "bias": 1.0,
        "input_length_norm": float(length) / 200.0,
        "word_count_norm": float(word_count) / 40.0,
        "digit_count_norm": min(float(digits) / 16.0, 2.0),
        "digit_ratio": float(digits) / max(1.0, float(length)),
        "contains_numbers": float(digits > 0),
        "contains_equation": float("=" in prompt and "<=" not in prompt),
        "contains_inequality": float("<=" in prompt or ">=" in prompt),
        "contains_arithmetic_ops": has_arith_ops,
        "contains_boolean_keywords": has_bool,
        "contains_graph_syntax": has_graph,
        "contains_sequence_marker": float(lower.endswith(", ?")),
        "contains_unit_syntax": has_unit,
        "contains_date_syntax": has_date,
        "contains_story_markers": has_story,
        "contains_question_mark": float("?" in prompt and not lower.endswith(", ?")),
        "sentence_count_norm": min(float(len(sentences)) / 5.0, 2.0),
    }


def _vectorize_features(features: dict[str, float]) -> np.ndarray:
    return np.array([float(features.get(name, 0.0)) for name in _FEATURE_ORDER], dtype=np.float64)


def _sigmoid_arr(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _fit_ridge_logistic(
    x_mat: np.ndarray, y_vec: np.ndarray, l2: float = 0.25, steps: int = 400
) -> np.ndarray:
    """Deterministic L2-regularized logistic regression fit on TRAIN only."""
    n_samples, n_features = x_mat.shape
    weights = np.zeros(n_features, dtype=np.float64)
    if len(set(y_vec.tolist())) <= 1:
        p = float(np.mean(y_vec)) if n_samples else 0.5
        p_clamped = min(max(p, 1e-3), 1.0 - 1e-3)
        weights[0] = math.log(p_clamped / (1.0 - p_clamped))
        return weights
    lr = 0.5
    for _ in range(steps):
        preds = _sigmoid_arr(x_mat @ weights)
        grad = (x_mat.T @ (preds - y_vec)) / max(1, n_samples) + l2 * weights / max(1, n_samples)
        weights -= lr * grad
    return weights


def build_router_dataset(
    config_path: Path,
    root: Path,
    *,
    experts: dict[str, ExpertAdapter] | None = None,
) -> dict[str, Any]:
    benchmark_config = load_benchmark_config(Path(config_path))
    manifest = yaml.safe_load(_manifest_path(root, benchmark_config).read_text(encoding="utf-8"))
    records = _read_records(root, manifest, "train")
    pool = (
        experts
        if experts is not None
        else core_experts(train_records=records, root=root)
    )

    rows = []
    label_counts: dict[str, int] = {eid: 0 for eid in pool}
    for record in records:
        utilities: dict[str, int] = {}
        for eid, adapter in pool.items():
            res = adapter.answer(record["id"], record["prompt"])
            ok = int(res.status == "ok" and res.answer == record["answer"])
            utilities[eid] = ok
            label_counts[eid] += ok
        rows.append(
            {
                "id": record["id"],
                "features": extract_features(record),
                "utilities": utilities,
            }
        )
    output = root / "data" / "benchmarks" / manifest["benchmark_id"] / "router-train.jsonl"
    if output.exists():
        raise RouterError(f"refusing to overwrite router dataset: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8"
    )
    return {
        "path": str(output.relative_to(root)),
        "records": len(rows),
        "labels": label_counts,
    }


def _save_router_artifact(artifact: dict[str, Any], output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    router_path = output_dir / "router.json"
    router_path.write_text(json.dumps(artifact, indent=2, sort_keys=True), encoding="utf-8")
    digest = sha256_file(router_path)
    (output_dir / "router.json.sha256").write_text(
        f"{digest}  router.json\n", encoding="utf-8"
    )
    return router_path


def load_router_artifact(output_dir: Path) -> dict[str, Any]:
    router_path = output_dir / "router.json"
    if not router_path.is_file():
        raise RouterError(f"router artifact does not exist: {router_path}")
    sidecar = output_dir / "router.json.sha256"
    if not sidecar.is_file():
        raise RouterError(f"router SHA-256 sidecar missing: {sidecar}")
    tokens = sidecar.read_text(encoding="utf-8").strip().split()
    if not tokens:
        raise RouterError(f"router SHA-256 sidecar is empty: {sidecar}")
    expected = tokens[0].lower()
    actual = sha256_file(router_path)
    if actual != expected:
        raise RouterError(
            f"router artifact SHA-256 mismatch: expected {expected}, got {actual}"
        )
    return json.loads(router_path.read_text(encoding="utf-8"))


def train_router(
    config_path: Path,
    benchmark_config_path: Path,
    root: Path,
    split: str = "train",
    *,
    experts: dict[str, ExpertAdapter] | None = None,
) -> dict[str, Any]:
    if split != "train":
        raise RouterError("router training is restricted to the TRAIN benchmark split")
    config = load_router_config(config_path)
    benchmark_config = load_benchmark_config(benchmark_config_path)
    manifest = yaml.safe_load(_manifest_path(root, benchmark_config).read_text(encoding="utf-8"))
    records = _read_records(root, manifest, split)
    pool = (
        experts
        if experts is not None
        else core_experts(train_records=records, root=root)
    )

    raw_vecs = np.stack([_vectorize_features(extract_features(rec)) for rec in records], axis=0)
    # Standardize non-bias features strictly on TRAIN
    feat_mean = np.mean(raw_vecs[:, 1:], axis=0)
    feat_std = np.maximum(np.std(raw_vecs[:, 1:], axis=0), 0.1)
    x_mat = raw_vecs.copy()
    x_mat[:, 1:] = (x_mat[:, 1:] - feat_mean) / feat_std

    expert_weights: dict[str, list[float]] = {}
    expert_train_accuracy: dict[str, float] = {}
    for eid, adapter in pool.items():
        y = np.array(
            [
                1.0
                if (
                    (res := adapter.answer(rec["id"], rec["prompt"])).status == "ok"
                    and res.answer == rec["answer"]
                )
                else 0.0
                for rec in records
            ],
            dtype=np.float64,
        )
        expert_train_accuracy[eid] = float(np.mean(y))
        w = _fit_ridge_logistic(x_mat, y)
        expert_weights[eid] = w.tolist()

    output = root / config.get("output_dir", "artifacts/routers/router-v1")
    artifact = {
        "schema_version": "2.0",
        "router_id": config["id"],
        "feature_order": list(_FEATURE_ORDER),
        "feature_mean": feat_mean.tolist(),
        "feature_std": feat_std.tolist(),
        "expert_weights": expert_weights,
        "expert_costs": {eid: _DEFAULT_EXPERT_COSTS.get(eid, 0.5) for eid in pool},
        "expert_train_accuracy": expert_train_accuracy,
        "confidence_threshold": float(config["confidence_threshold"]),
        "cost_weight": float(config["cost_weight"]),
        "ood_z_threshold": float(config["ood_z_threshold"]),
        "train_split_sha256": manifest["splits"]["train"]["sha256"],
        "leakage_free": True,
    }
    router_path = _save_router_artifact(artifact, output)
    artifact_sha = sha256_file(router_path)

    metadata = {
        "router_id": config["id"],
        "train_records": len(records),
        "experts": list(pool),
        "expert_train_accuracy": expert_train_accuracy,
        "leakage_free": True,
        "router_sha256": artifact_sha,
    }
    (output / "metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8"
    )
    return {
        "model": "cost_aware_multi_label_logistic",
        "train_records": len(records),
        "experts": list(pool),
        "expert_train_accuracy": expert_train_accuracy,
        "router_sha256": artifact_sha,
        "leakage_free": True,
        "artifact_dir": str(output),
    }


def route_prompt_with_artifact(
    artifact: dict[str, Any],
    prompt: str,
    *,
    confidence_threshold: float | None = None,
    cost_weight: float | None = None,
    available_experts: set[str] | None = None,
) -> dict[str, Any]:
    """Route a single prompt using only prompt features (zero category leakage)."""
    features = extract_features(prompt)
    vec = _vectorize_features(features)
    mean = np.asarray(artifact["feature_mean"], dtype=np.float64)
    std = np.asarray(artifact["feature_std"], dtype=np.float64)
    z_vec = (vec[1:] - mean) / std
    ood_score = float(np.max(np.abs(z_vec)))
    ood_limit = float(artifact.get("ood_z_threshold", 6.0))

    thresh = (
        float(confidence_threshold)
        if confidence_threshold is not None
        else float(artifact.get("confidence_threshold", 0.55))
    )
    lam = (
        float(cost_weight)
        if cost_weight is not None
        else float(artifact.get("cost_weight", 0.15))
    )

    x_std = vec.copy()
    x_std[1:] = z_vec

    probs: dict[str, float] = {}
    utilities: dict[str, float] = {}
    costs = artifact.get("expert_costs", {})
    for eid, w_list in artifact["expert_weights"].items():
        if available_experts is not None and eid not in available_experts:
            continue
        w = np.asarray(w_list, dtype=np.float64)
        prob = float(_sigmoid_arr(np.array([float(np.dot(x_std, w))]))[0])
        probs[eid] = prob
        utilities[eid] = prob - lam * float(costs.get(eid, 0.5))

    if ood_score > ood_limit or not probs:
        return {
            "selected_expert": "abstain",
            "selected_experts": [],
            "confidence": 0.0,
            "ood_score": ood_score,
            "probabilities": probs,
            "utilities": utilities,
            "features": features,
        }

    ranked = sorted(utilities, key=lambda eid: (-utilities[eid], costs.get(eid, 0.5), eid))
    best_eid = ranked[0]
    best_prob = probs[best_eid]
    if best_prob < thresh:
        return {
            "selected_expert": "abstain",
            "selected_experts": [],
            "confidence": best_prob,
            "ood_score": ood_score,
            "probabilities": probs,
            "utilities": utilities,
            "features": features,
        }

    # Select best specialist plus at most one complementary runner-up within margin if helpful
    selected = [best_eid]
    for candidate in ranked[1:]:
        if probs[candidate] >= thresh and (utilities[best_eid] - utilities[candidate]) <= 0.12:
            selected.append(candidate)
            break

    return {
        "selected_expert": best_eid,
        "selected_experts": selected,
        "confidence": best_prob,
        "ood_score": ood_score,
        "probabilities": probs,
        "utilities": utilities,
        "features": features,
    }


def route_prompt(
    config_path: Path,
    prompt: str,
    category: str | None = None,
    root: Path | None = None,
) -> dict[str, Any]:
    """CLI-compatible routing entry point (`category` is ignored to prevent leakage)."""
    del category  # Never leak ground-truth category into routing decisions.
    config = load_router_config(config_path)
    base = root if root is not None else Path.cwd()
    output = base / config.get("output_dir", "artifacts/routers/router-v1")
    artifact = load_router_artifact(output)
    return route_prompt_with_artifact(
        artifact,
        prompt,
        confidence_threshold=config["confidence_threshold"],
        cost_weight=config["cost_weight"],
    )


def evaluate_router(
    config_path: Path,
    benchmark_config_path: Path,
    root: Path,
    split: str = "validation",
    *,
    experts: dict[str, ExpertAdapter] | None = None,
) -> dict[str, Any]:
    config = load_router_config(config_path)
    benchmark_config = load_benchmark_config(benchmark_config_path)
    manifest = yaml.safe_load(_manifest_path(root, benchmark_config).read_text(encoding="utf-8"))
    records = _read_records(root, manifest, split)
    train_records = _read_records(root, manifest, "train")
    pool = (
        experts
        if experts is not None
        else core_experts(train_records=train_records, root=root)
    )
    output = root / config.get("output_dir", "artifacts/routers/router-v1")
    artifact = load_router_artifact(output)

    routed_correct = 0
    always_symbolic_correct = 0
    abstained = 0
    selected_calls = 0
    traces = []
    for record in records:
        decision = route_prompt_with_artifact(
            artifact,
            record["prompt"],
            confidence_threshold=config["confidence_threshold"],
            cost_weight=config["cost_weight"],
            available_experts=set(pool),
        )
        sym_res = pool["symbolic"].answer(record["id"], record["prompt"])
        always_symbolic_correct += int(
            sym_res.status == "ok" and sym_res.answer == record["answer"]
        )
        selected_ids = decision["selected_experts"]
        if not selected_ids:
            abstained += 1
            traces.append({"task_id": record["id"], "selected": "abstain", "correct": False})
            continue
        selected_calls += len(selected_ids)
        any_correct = False
        for eid in selected_ids:
            res = pool[eid].answer(record["id"], record["prompt"])
            if res.status == "ok" and res.answer == record["answer"]:
                any_correct = True
                break
        routed_correct += int(any_correct)
        traces.append(
            {
                "task_id": record["id"],
                "selected": selected_ids,
                "confidence": decision["confidence"],
                "correct": any_correct,
            }
        )

    n = len(records)
    return {
        "split": split,
        "records": n,
        "router_accuracy": routed_correct / n if n else 0.0,
        "always_symbolic_accuracy": always_symbolic_correct / n if n else 0.0,
        "abstained": abstained,
        "selected_expert_calls": selected_calls,
        "mean_calls_per_request": selected_calls / n if n else 0.0,
        "decision_trace": traces[:5],
        "trace_hash": hashlib.sha256(
            json.dumps(traces, sort_keys=True).encode("utf-8")
        ).hexdigest(),
    }
