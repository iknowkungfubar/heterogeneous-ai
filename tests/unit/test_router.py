from pathlib import Path

import pytest
import yaml

from hai.evaluation.benchmark import _manifest_path, _read_records, generate_benchmark
from hai.experts.protocol import core_experts
from hai.routing.router import (
    RouterError,
    extract_features,
    load_router_artifact,
    load_router_config,
    route_prompt,
    train_router,
)


def test_router_features_have_zero_category_leakage() -> None:
    prompt = "3*x + 4 = 19"
    first = extract_features({"category": "linear_equations", "prompt": prompt})
    second = extract_features({"category": "language_classification", "prompt": prompt})
    third = extract_features(prompt)

    assert first == second == third
    assert "task_type" not in first
    assert "symbolic_applicable" not in first
    assert first["contains_numbers"] == 1.0
    assert first["contains_equation"] == 1.0
    assert first["contains_graph_syntax"] == 0.0


def test_router_config_has_fail_closed_threshold() -> None:
    config = load_router_config(Path("configs/routing/default.yaml"))

    assert config["id"] == "router-v1"
    assert config["confidence_threshold"] == 0.75


def test_cost_aware_router_trains_on_train_only_and_abstains_on_ood(tmp_path: Path) -> None:
    bench_cfg = tmp_path / "bench.yaml"
    bench_cfg.write_text(
        """id: core-objective-v2
version: 2
split_seed: 2026
samples_per_category: 8
categories:
  arithmetic: true
  linear_equations: true
  language_classification: true
  word_problems: true
""",
        encoding="utf-8",
    )
    generate_benchmark(bench_cfg, tmp_path)
    router_cfg = tmp_path / "router.yaml"
    router_cfg.write_text(
        """id: router-v2
output_dir: artifacts/routers/router-v2
confidence_threshold: 0.50
cost_weight: 0.15
ood_z_threshold: 4.0
""",
        encoding="utf-8",
    )
    with pytest.raises(RouterError, match="TRAIN"):
        train_router(router_cfg, bench_cfg, tmp_path, split="validation")

    manifest = yaml.safe_load(_manifest_path(tmp_path, {"id": "core-objective-v2"}).read_text())
    train_records = _read_records(tmp_path, manifest, "train")
    experts = core_experts(train_records=train_records)

    summary = train_router(router_cfg, bench_cfg, tmp_path, split="train", experts=experts)
    assert summary["leakage_free"] is True
    assert summary["router_sha256"]

    # Routing ignores any passed category and dispatches solely on prompt features
    r_math = route_prompt(router_cfg, "12 + 4 * 5", category="wrong_label", root=tmp_path)
    assert r_math["selected_expert"] == "symbolic"

    r_prose = route_prompt(
        router_cfg,
        "In the test report 9, our mentor was patient and generous, and shared clear notes.",
        category="wrong_label",
        root=tmp_path,
    )
    assert r_prose["selected_expert"] in {"wtable-lm", "neuro-symbolic"}

    r_ood = route_prompt(router_cfg, "x" * 2500 + " ??? ###", root=tmp_path)
    assert r_ood["selected_expert"] == "abstain"


def test_load_router_requires_sha256_sidecar(tmp_path: Path) -> None:
    router_dir = tmp_path / "router"
    router_dir.mkdir(parents=True, exist_ok=True)
    (router_dir / "router.json").write_text("{}", encoding="utf-8")
    with pytest.raises(RouterError, match="sidecar missing"):
        load_router_artifact(router_dir)
