from pathlib import Path

import pytest
import yaml

pytest.importorskip("torch", exc_type=ImportError)

from hai.models.gnn import (
    _graph,
    _inductive_relational_dataset,
    compare_gnn,
    evaluate_gnn,
    graph_baseline,
    load_gnn_config,
    train_gnn,
)


def test_graph_generation_is_deterministic():
    config = load_gnn_config(Path("configs/models/gnn.yaml"))

    first = _graph(config)
    second = _graph(config)

    assert first["graph_hash"] == second["graph_hash"]
    assert first["graph_hash"] == "2bbe8387acd0a927f12d39600753545b32d30a3d5c5e9198c21105a73d16678a"
    assert first["train"].tolist() == second["train"].tolist()
    assert graph_baseline(first, "validation", config["classes"]) == 1.0


def test_scratch_gnn_checkpoint_round_trip(tmp_path):
    config = yaml.safe_load(Path("configs/models/gnn.yaml").read_text(encoding="utf-8"))
    config.update({"training_steps": 3, "output_dir": "gnn-checkpoint"})
    config_path = tmp_path / "gnn.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    metadata = train_gnn(config_path, tmp_path)
    result = evaluate_gnn(config_path, tmp_path, "validation")

    assert metadata["initialization"] == "random"
    assert metadata["checkpoint_sha256"] == result["checkpoint_sha256"]
    assert metadata["graph_hash"] == result["graph_hash"]
    assert result["split"] == "validation"


def test_inductive_gnn_v2_dataset_splits_are_disjoint_and_deterministic():
    config = load_gnn_config(Path("configs/models/gnn-v2.yaml"))
    config["train_graphs"] = 10
    config["validation_graphs"] = 6
    config["test_graphs"] = 6

    first = _inductive_relational_dataset(config)
    second = _inductive_relational_dataset(config)

    assert first["graph_hash"] == second["graph_hash"]
    assert len(first["train"]) == 10
    assert len(first["validation"]) == 6
    assert len(first["test"]) == 6
    assert len(first["validation_cal"]) + len(first["validation_eval"]) == 6
    train_ids = {g["graph_id"] for g in first["train"]}
    val_ids = {g["graph_id"] for g in first["validation"]}
    test_ids = {g["graph_id"] for g in first["test"]}
    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)


def test_inductive_gnn_v2_train_eval_and_baselines_respect_requested_split(tmp_path):
    config = load_gnn_config(Path("configs/models/gnn-v2.yaml"))
    config.update(
        {
            "seeds": [1337, 2027],
            "train_graphs": 16,
            "validation_graphs": 8,
            "test_graphs": 8,
            "nodes_per_graph": [10, 12],
            "epochs": 2,
            "batch_size": 8,
            "bootstrap_iterations": 50,
            "output_dir": "gnn-v2-ckpt",
        }
    )
    config_path = tmp_path / "gnn-v2.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    meta = train_gnn(config_path, tmp_path)
    val_res = compare_gnn(config_path, tmp_path, "validation")
    test_res = compare_gnn(config_path, tmp_path, "test")

    assert meta["gnn_id"] == "gnn-v2"
    assert meta["initialization"] == "random"
    assert (tmp_path / "gnn-v2-ckpt" / "calibrator.json.sha256").is_file()
    assert val_res["split"] == "validation"
    assert test_res["split"] == "test"
    # Requested split must actually control baseline & model evaluation
    assert val_res["mlp_accuracy"] != test_res["mlp_accuracy"] or (
        val_res["nodes_evaluated"] != test_res["nodes_evaluated"]
    )
    assert len(val_res["gnn_95ci"]) == 2
    assert len(test_res["best_baseline_95ci"]) == 2
    assert "topology_baseline_accuracy" in test_res
    assert "majority_baseline_accuracy" in test_res
    assert "random_baseline_accuracy" in test_res
