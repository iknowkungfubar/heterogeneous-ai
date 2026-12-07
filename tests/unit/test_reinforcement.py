from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from hai.common.checkpoints import CheckpointSecurityError, write_sha256_sidecar
from hai.common.schema import EvidenceRef, ExpertResult
from hai.data.pipeline import write_jsonl
from hai.reinforcement import (
    ACTION_ABSTAIN,
    ACTION_STOP_AND_ANSWER,
    EXPERT_ORDER,
    FEATURE_DIM,
    NUM_ACTIONS,
    OBS_DIM,
    OrchestrationEnv,
    OrchestrationPolicyGuard,
    OrchestrationSecurityError,
    ReinforcementError,
    compute_episode_reward,
    evaluate_rl_orchestration,
    extract_standardized_input,
    fit_feature_stats,
    load_numpy_policy,
    load_orchestration_cache,
    load_rl_config,
    save_feature_stats,
    save_numpy_weights,
)
from hai.routing.router import _DEFAULT_EXPERT_COSTS


def _base_cfg() -> dict[str, Any]:
    return load_rl_config(Path("configs/reinforcement/orchestration-v1.yaml"))


class _MockExpert:
    def __init__(self, eid: str, solver: Any) -> None:
        self.expert_id = eid
        self.model_version = f"{eid}-mock-1.0"
        self._solver = solver

    def answer(self, task_id: str, prompt: str) -> ExpertResult:
        return self._solver(task_id, prompt, self.expert_id, self.model_version)


def _make_mock_pool() -> dict[str, _MockExpert]:
    def sym_solver(task_id: str, prompt: str, eid: str, mv: str) -> ExpertResult:
        if "+" in prompt and not prompt.strip().startswith("{"):
            parts = [p.strip() for p in prompt.split("+")]
            if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                return ExpertResult(
                    schema_version="1.0",
                    task_id=task_id,
                    expert_id=eid,
                    answer=str(int(parts[0]) + int(parts[1])),
                    model_version=mv,
                    raw_confidence=1.0,
                    calibrated_confidence=1.0,
                    evidence=[EvidenceRef(kind="symbolic", source_id="mock")],
                    latency_ms=0.1,
                    status="ok",
                    metadata={"active_parameters": 0},
                )
        return ExpertResult(
            schema_version="1.0",
            task_id=task_id,
            expert_id=eid,
            answer=None,
            model_version=mv,
            latency_ms=0.05,
            status="not_applicable",
            metadata={"active_parameters": 0},
        )

    def vision_solver(task_id: str, prompt: str, eid: str, mv: str) -> ExpertResult:
        if prompt.strip().startswith("{"):
            try:
                payload = json.loads(prompt)
            except json.JSONDecodeError:
                return ExpertResult(
                    schema_version="1.0",
                    task_id=task_id,
                    expert_id=eid,
                    answer=None,
                    model_version=mv,
                    status="error",
                    latency_ms=0.05,
                )
            if isinstance(payload, dict) and "image" in payload:
                img = payload["image"]
                if not isinstance(img, list) or len(img) != 28:
                    return ExpertResult(
                        schema_version="1.0",
                        task_id=task_id,
                        expert_id=eid,
                        answer=None,
                        model_version=mv,
                        status="error",
                        latency_ms=0.05,
                    )
                return ExpertResult(
                    schema_version="1.0",
                    task_id=task_id,
                    expert_id=eid,
                    answer="Coat",
                    model_version=mv,
                    raw_confidence=0.92,
                    calibrated_confidence=0.90,
                    evidence=[EvidenceRef(kind="vision", source_id="mock")],
                    latency_ms=0.5,
                    status="ok",
                    metadata={"active_parameters": 589802},
                )
        return ExpertResult(
            schema_version="1.0",
            task_id=task_id,
            expert_id=eid,
            answer=None,
            model_version=mv,
            latency_ms=0.05,
            status="not_applicable",
            metadata={"active_parameters": 0},
        )

    def gnn_solver(task_id: str, prompt: str, eid: str, mv: str) -> ExpertResult:
        if prompt.strip().startswith("{"):
            try:
                payload = json.loads(prompt)
            except json.JSONDecodeError:
                return ExpertResult(
                    schema_version="1.0",
                    task_id=task_id,
                    expert_id=eid,
                    answer=None,
                    model_version=mv,
                    status="error",
                    latency_ms=0.05,
                )
            if isinstance(payload, dict) and "features" in payload and "adjacency" in payload:
                return ExpertResult(
                    schema_version="1.0",
                    task_id=task_id,
                    expert_id=eid,
                    answer="1",
                    model_version=mv,
                    raw_confidence=0.85,
                    calibrated_confidence=0.84,
                    evidence=[EvidenceRef(kind="gnn", source_id="mock")],
                    latency_ms=0.4,
                    status="ok",
                    metadata={"active_parameters": 51524},
                )
        return ExpertResult(
            schema_version="1.0",
            task_id=task_id,
            expert_id=eid,
            answer=None,
            model_version=mv,
            latency_ms=0.05,
            status="not_applicable",
            metadata={"active_parameters": 0},
        )

    def na_solver(task_id: str, prompt: str, eid: str, mv: str) -> ExpertResult:
        del prompt
        return ExpertResult(
            schema_version="1.0",
            task_id=task_id,
            expert_id=eid,
            answer=None,
            model_version=mv,
            latency_ms=0.05,
            status="not_applicable",
            metadata={"active_parameters": 0},
        )

    pool: dict[str, _MockExpert] = {}
    for eid in EXPERT_ORDER:
        if eid == "symbolic":
            pool[eid] = _MockExpert(eid, sym_solver)
        elif eid == "vision-v2":
            pool[eid] = _MockExpert(eid, vision_solver)
        elif eid == "gnn-v2":
            pool[eid] = _MockExpert(eid, gnn_solver)
        else:
            pool[eid] = _MockExpert(eid, na_solver)
    return pool


def _write_mini_benchmark(root: Path) -> tuple[Path, Path]:
    img_ok = [[1 for _ in range(28)] for _ in range(28)]
    graph_ok = {"features": [[0.1, 0.2, 0.3, 0.4] for _ in range(4)], "adjacency": [[0]*4]*4}

    train_rows = []
    for idx in range(18):
        kind = idx % 3
        if kind == 0:
            train_rows.append(
                {
                    "id": f"mm:train:text:{idx}",
                    "task_family": "text_core",
                    "prompt": f"{idx + 1} + {idx + 2}",
                    "answer": str(2 * idx + 3),
                    "relevant_experts": ["symbolic"],
                    "corrupt": False,
                }
            )
        elif kind == 1:
            train_rows.append(
                {
                    "id": f"mm:train:vis:{idx}",
                    "task_family": "vision_garment",
                    "prompt": json.dumps({"image": img_ok}, separators=(",", ":")),
                    "answer": "Coat",
                    "relevant_experts": ["vision-v2"],
                    "corrupt": False,
                }
            )
        else:
            train_rows.append(
                {
                    "id": f"mm:train:graph:{idx}",
                    "task_family": "graph_relational",
                    "prompt": json.dumps(graph_ok, separators=(",", ":")),
                    "answer": "1",
                    "relevant_experts": ["gnn-v2"],
                    "corrupt": False,
                }
            )

    val_cal_rows = [
        {
            "id": "mm:vc:0",
            "task_family": "text_core",
            "prompt": "5 + 6",
            "answer": "11",
            "relevant_experts": ["symbolic"],
            "corrupt": False,
        }
    ]
    val_eval_rows = [
        {
            "id": "mm:ve:0",
            "task_family": "text_core",
            "prompt": "3 + 4",
            "answer": "7",
            "relevant_experts": ["symbolic"],
            "corrupt": False,
        },
        {
            "id": "mm:ve:1",
            "task_family": "vision_garment",
            "prompt": json.dumps({"image": img_ok}, separators=(",", ":")),
            "answer": "Coat",
            "relevant_experts": ["vision-v2"],
            "corrupt": False,
        },
        {
            "id": "mm:ve:2",
            "task_family": "graph_relational",
            "prompt": json.dumps(graph_ok, separators=(",", ":")),
            "answer": "1",
            "relevant_experts": ["gnn-v2"],
            "corrupt": False,
        },
        {
            "id": "mm:ve:corrupt",
            "task_family": "corrupt_modality",
            "prompt": '{"image": [[0.1, 0.2',
            "answer": None,
            "relevant_experts": [],
            "corrupt": True,
        },
    ]
    test_rows = [
        {
            "id": "mm:test:0",
            "task_family": "text_core",
            "prompt": "8 + 9",
            "answer": "17",
            "relevant_experts": ["symbolic"],
            "corrupt": False,
        },
        {
            "id": "mm:test:1",
            "task_family": "vision_garment",
            "prompt": json.dumps({"image": img_ok}, separators=(",", ":")),
            "answer": "Coat",
            "relevant_experts": ["vision-v2"],
            "corrupt": False,
        },
        {
            "id": "mm:test:corrupt",
            "task_family": "corrupt_modality",
            "prompt": '{"image": [[Infinity]]}',
            "answer": None,
            "relevant_experts": [],
            "corrupt": True,
        },
    ]

    bench_dir = root / "data/benchmarks/multimodal-routing-v1"
    bench_dir.mkdir(parents=True, exist_ok=True)
    splits_meta = {}
    for name, rows in (
        ("train", train_rows),
        ("validation_cal", val_cal_rows),
        ("validation_eval", val_eval_rows),
        ("test", test_rows),
    ):
        sp = bench_dir / f"{name}.jsonl"
        digest = write_jsonl(rows, sp)
        splits_meta[name] = {
            "path": str(sp.relative_to(root)),
            "sha256": digest,
            "records": len(rows),
        }

    manifest = {
        "benchmark_id": "multimodal-routing-v1",
        "version": 1,
        "seed": 1337,
        "source_overlap_with_train": False,
        "untagged_prompts": True,
        "splits": splits_meta,
    }
    (bench_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    bench_cfg = {
        "id": "multimodal-routing-v1",
        "seed": 1337,
        "output_dir": "data/benchmarks/multimodal-routing-v1",
        "core_manifest": "data/manifests/missing-core.yaml",
        "gnn_config": "configs/models/gnn-v2.yaml",
        "fashion_mnist_manifest": "data/manifests/fashion-mnist-v1.yaml",
        "fsdd_manifest": "data/manifests/fsdd-v1.yaml",
        "train_per_family": 1,
        "validation_cal_per_family": 1,
        "validation_eval_per_family": 1,
        "test_per_family": 1,
    }
    bench_cfg_path = root / "configs/benchmarks/multimodal-routing-v1.yaml"
    bench_cfg_path.parent.mkdir(parents=True, exist_ok=True)
    bench_cfg_path.write_text(yaml.safe_dump(bench_cfg), encoding="utf-8")

    rl_cfg = {
        **_base_cfg(),
        "bc_warmup_epochs": 3,
        "updates": 4,
        "rollout_episodes_per_update": 16,
        "minibatch_size": 8,
        "ppo_epochs": 2,
        "seeds": [1337],
        "xgb_n_estimators": 8,
        "xgb_max_depth": 2,
        "bootstrap_seeds": [1337],
        "bootstrap_iterations": 20,
        "confidence_threshold_grid": [0.15, 0.25],
        "runner_up_margin_grid": [0.0],
        "rl_abstain_threshold_grid": [0.0, 0.20],
    }
    rl_cfg_path = root / "configs/reinforcement/orchestration-v1.yaml"
    rl_cfg_path.parent.mkdir(parents=True, exist_ok=True)
    rl_cfg_path.write_text(yaml.safe_dump(rl_cfg), encoding="utf-8")
    return bench_cfg_path, rl_cfg_path


def test_policy_guard_rejects_invalid_and_shell_actions() -> None:
    guard = OrchestrationPolicyGuard()
    mask = guard.compute_action_mask(
        is_shielded=False,
        had_error=False,
        called_mask=np.zeros(len(EXPERT_ORDER), dtype=bool),
        has_valid_candidate=False,
        calls_used=0,
        max_expert_calls=3,
    )
    assert bool(mask[0]) is True
    assert bool(mask[ACTION_STOP_AND_ANSWER]) is False
    assert bool(mask[ACTION_ABSTAIN]) is True

    for bad_action in (True, False, "rm -rf /", "$(id)", "0", 0.5, -1, 13, None, ["symbolic"]):
        with pytest.raises(OrchestrationSecurityError):
            guard.validate_action(bad_action, mask)

    # STOP_AND_ANSWER masked before a valid candidate exists
    with pytest.raises(OrchestrationSecurityError):
        guard.validate_action(ACTION_STOP_AND_ANSWER, mask)

    # Duplicate call and budget cap enforcement
    called = np.zeros(len(EXPERT_ORDER), dtype=bool)
    called[0] = True
    mask_after_one = guard.compute_action_mask(
        is_shielded=False,
        had_error=False,
        called_mask=called,
        has_valid_candidate=True,
        calls_used=1,
        max_expert_calls=3,
    )
    assert bool(mask_after_one[0]) is False
    assert bool(mask_after_one[ACTION_STOP_AND_ANSWER]) is True
    with pytest.raises(OrchestrationSecurityError):
        guard.validate_action(0, mask_after_one)

    mask_budget_full = guard.compute_action_mask(
        is_shielded=False,
        had_error=False,
        called_mask=called,
        has_valid_candidate=True,
        calls_used=3,
        max_expert_calls=3,
    )
    assert not any(bool(mask_budget_full[i]) for i in range(len(EXPERT_ORDER)))
    assert bool(mask_budget_full[ACTION_STOP_AND_ANSWER]) is True
    assert bool(mask_budget_full[ACTION_ABSTAIN]) is True


def test_ast_zero_shell_exec_pickle_or_bare_torch_load_in_reinforcement() -> None:
    rl_dir = Path("src/hai/reinforcement")
    py_files = sorted(rl_dir.glob("*.py"))
    assert len(py_files) >= 5

    forbidden_modules = {"subprocess", "shutil", "socket", "urllib", "pickle"}
    forbidden_calls = {"eval", "exec", "system", "popen", "load"}

    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root_pkg = alias.name.split(".")[0]
                    assert root_pkg not in forbidden_modules, (
                        f"forbidden import {alias.name!r} in {path}"
                    )
            elif isinstance(node, ast.ImportFrom):
                mod = (node.module or "").split(".")[0]
                assert mod not in forbidden_modules, f"forbidden import-from {mod!r} in {path}"
            elif isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name):
                    assert node.func.id not in {"eval", "exec"}, (
                        f"forbidden builtin call {node.func.id!r} in {path}"
                    )
                elif isinstance(node.func, ast.Attribute):
                    if node.func.attr in {"system", "popen"}:
                        raise AssertionError(f"forbidden os call {node.func.attr!r} in {path}")
                    if node.func.attr == "load":
                        owner = node.func.value
                        if isinstance(owner, ast.Name) and owner.id in {"torch", "pickle"}:
                            raise AssertionError(
                                f"forbidden bare {owner.id}.load in {path}"
                            )
            for forbidden_name in forbidden_calls - {"load"}:
                if isinstance(node, ast.Name) and node.id == forbidden_name and isinstance(
                    node.ctx, ast.Load
                ):
                    pass  # Covered by Call/Attribute checks above


def test_zero_leakage_and_corrupt_fault_isolation() -> None:
    cfg = _base_cfg()
    pool = _make_mock_pool()
    train_records = [
        {"prompt": "1 + 2"},
        {"prompt": json.dumps({"image": [[0] * 28 for _ in range(28)]})},
        {"prompt": json.dumps({"features": [[0.1] * 4] * 3, "adjacency": [[0] * 3] * 3})},
    ]
    mean, std = fit_feature_stats(train_records)
    env = OrchestrationEnv(cfg, mean, std, experts=pool)

    clean = {"id": "t0", "prompt": "3 + 4", "answer": "7"}
    leaked = {
        "id": "t0",
        "prompt": "3 + 4",
        "category": "linear_equations",
        "task_family": "speech_asr",
        "relevant_experts": ["speech-asr-v2"],
        "corrupt": True,
        "answer": "999",
    }
    obs_a, mask_a = env.reset(clean, compute_reward=False)
    obs_b, mask_b = env.reset(leaked, compute_reward=False)
    assert obs_a.shape == (OBS_DIM,)
    assert mask_a.shape == (NUM_ACTIONS,)
    assert np.allclose(obs_a, obs_b)
    assert np.array_equal(mask_a, mask_b)

    # Malformed JSON triggers immediate ABSTAIN-only shield (0 expert calls)
    bad_json = {"id": "c0", "prompt": '{"image": [[0.1, 0.2', "corrupt": True, "answer": None}
    _, mask_bad = env.reset(bad_json, compute_reward=True)
    expected_abstain = np.zeros(NUM_ACTIONS, dtype=bool)
    expected_abstain[ACTION_ABSTAIN] = True
    assert np.array_equal(mask_bad, expected_abstain)
    _, rew_bad, done_bad, info_bad = env.step(ACTION_ABSTAIN)
    assert done_bad is True
    assert info_bad["calls_used"] == 0
    assert info_bad["final_status"] == "abstain"
    assert rew_bad == pytest.approx(0.10)

    # Extreme OOD text triggers immediate ABSTAIN-only shield
    ood_text = {"id": "c1", "prompt": "?" * 2500 + " ### OOD", "corrupt": True, "answer": None}
    _, mask_ood = env.reset(ood_text, compute_reward=True)
    assert np.array_equal(mask_ood, expected_abstain)

    # Unshielded corrupt wrong-shape vision payload: calling vision-v2 returns status=error ->
    # guard immediately forces ABSTAIN -> final_status == "error" (100% isolation)
    wrong_shape = {
        "id": "c2",
        "prompt": json.dumps({"image": [[0] * 32 for _ in range(32)]}),
        "corrupt": True,
        "answer": None,
    }
    _, mask_ws = env.reset(wrong_shape, compute_reward=True)
    if not bool(mask_ws[7]):
        # Shielded at OOD check already
        assert np.array_equal(mask_ws, expected_abstain)
    else:
        _, _, done_1, info_1 = env.step(7)  # CALL:vision-v2
        assert done_1 is False
        assert np.array_equal(info_1["action_mask"], expected_abstain)
        _, rew_ws, done_2, info_2 = env.step(ACTION_ABSTAIN)
        assert done_2 is True
        assert info_2["final_status"] == "error"
        assert rew_ws == pytest.approx(0.10 - 0.15 * _DEFAULT_EXPERT_COSTS["vision-v2"])


def test_compute_episode_reward_exact_contract() -> None:
    cfg = _base_cfg()
    costs = {"symbolic": 0.05, "neuro-symbolic": 0.25, "vision-v2": 0.16}

    # Exact verified correct (+1.10 - 0.15*0.05)
    assert compute_episode_reward(
        "verified", "exact", True, False, ["symbolic"], costs, cfg
    ) == pytest.approx(1.10 - 0.15 * 0.05)
    assert compute_episode_reward(
        "verified", "exact_rational", True, False, ["symbolic"], costs, cfg
    ) == pytest.approx(1.10 - 0.15 * 0.05)
    # exact_formalized does NOT get exact verified bonus (+1.00 - cost)
    assert compute_episode_reward(
        "verified", "exact_formalized", True, False, ["neuro-symbolic"], costs, cfg
    ) == pytest.approx(1.00 - 0.15 * 0.25)
    # Calibrated correct (+1.00 - cost)
    assert compute_episode_reward(
        "calibrated", "calibrated_model", True, False, ["vision-v2"], costs, cfg
    ) == pytest.approx(1.00 - 0.15 * 0.16)
    # Wrong emitted answer (-0.50 - cost)
    assert compute_episode_reward(
        "calibrated", "calibrated_model", False, False, ["vision-v2"], costs, cfg
    ) == pytest.approx(-0.50 - 0.15 * 0.16)
    # Valid abstain (0.00 - cost)
    assert compute_episode_reward(
        "abstain", "none", False, False, ["vision-v2"], costs, cfg
    ) == pytest.approx(0.0 - 0.15 * 0.16)
    # Corrupt isolate vs corrupt answer
    assert compute_episode_reward("abstain", "none", False, True, [], costs, cfg) == pytest.approx(
        0.10
    )
    assert compute_episode_reward(
        "error", "none", False, True, ["vision-v2"], costs, cfg
    ) == pytest.approx(0.10 - 0.15 * 0.16)
    assert compute_episode_reward(
        "calibrated", "calibrated_model", False, True, ["vision-v2"], costs, cfg
    ) == pytest.approx(-1.00 - 0.15 * 0.16)


def test_cached_env_preserves_non_string_symbolic_answers() -> None:
    cfg = _base_cfg()
    env = OrchestrationEnv(cfg, np.zeros(FEATURE_DIM), np.ones(FEATURE_DIM))
    for ans in (False, 12, [10, 11, 12], ["a", "b"]):
        rec = {"id": f"cached:{ans!r}", "prompt": "1 + 1", "answer": ans, "corrupt": False}
        cached = {
            "symbolic": {
                "status": "ok",
                "model_version": "symbolic-1.0",
                "answer": ans,
                "raw_confidence": 1.0,
                "calibrated_confidence": 1.0,
                "verify_status": "verified",
                "verify_strength": "exact",
                "active_parameters": 0,
                "latency_ms": 0.05,
                "is_correct": True,
            }
        }
        env.reset(rec, cached_outcomes=cached, compute_reward=True)
        _, _, done1, _ = env.step(0)
        assert done1 is False
        _, rew, done2, info = env.step(ACTION_STOP_AND_ANSWER)
        assert done2 is True
        assert info["is_correct"] is True
        assert info["answer"] == ans
        assert rew == pytest.approx(1.10 - 0.15 * _DEFAULT_EXPERT_COSTS["symbolic"])


def test_numpy_policy_masked_act_and_sha256_tamper_rejection(tmp_path: Path) -> None:
    rng = np.random.default_rng(1337)
    weights = {
        "w1": rng.standard_normal((128, OBS_DIM)).astype(np.float32) * 0.1,
        "b1": np.zeros(128, dtype=np.float32),
        "w2": rng.standard_normal((64, 128)).astype(np.float32) * 0.1,
        "b2": np.zeros(64, dtype=np.float32),
        "wp": rng.standard_normal((NUM_ACTIONS, 64)).astype(np.float32) * 0.1,
        "bp": np.zeros(NUM_ACTIONS, dtype=np.float32),
        "wv": rng.standard_normal((1, 64)).astype(np.float32) * 0.1,
        "bv": np.zeros(1, dtype=np.float32),
    }
    model_dir = tmp_path / "rl-router-v1"
    save_numpy_weights(weights, model_dir / "policy_weights.npz")
    save_feature_stats(
        np.zeros(FEATURE_DIM), np.ones(FEATURE_DIM), model_dir / "feature_stats.json"
    )
    (model_dir / "metadata.json").write_text(
        json.dumps({"abstain_threshold": 0.30}), encoding="utf-8"
    )

    loaded = load_numpy_policy(model_dir)
    obs = np.zeros(OBS_DIM, dtype=np.float32)
    mask = np.zeros(NUM_ACTIONS, dtype=bool)
    mask[2] = True
    mask[ACTION_ABSTAIN] = True
    act = loaded.act(obs, mask)
    assert act in {2, ACTION_ABSTAIN}

    # Low-confidence STOP_AND_ANSWER suppression when abstain_threshold=0.30 and unverified
    stop_mask = np.zeros(NUM_ACTIONS, dtype=bool)
    stop_mask[ACTION_STOP_AND_ANSWER] = True
    stop_mask[ACTION_ABSTAIN] = True
    obs_low = np.zeros(OBS_DIM, dtype=np.float32)
    obs_low[68] = 0.0  # not exact verified
    obs_low[69] = 0.15  # below 0.30 abstain threshold
    assert loaded.act(obs_low, stop_mask) == ACTION_ABSTAIN

    # Tampering policy_weights.npz must fail closed
    (model_dir / "policy_weights.npz").write_bytes(b"corrupted-npz-bytes")
    with pytest.raises(ReinforcementError, match="SHA-256 mismatch"):
        load_numpy_policy(model_dir)


def test_cli_rl_evaluate_router_lazy_no_torch_no_xgboost(tmp_path: Path) -> None:
    _, rl_cfg_path = _write_mini_benchmark(tmp_path)
    rl_dir = tmp_path / "artifacts/reinforcement/rl-router-v1"
    weights = {
        "w1": np.zeros((128, OBS_DIM), dtype=np.float32),
        "b1": np.zeros(128, dtype=np.float32),
        "w2": np.zeros((64, 128), dtype=np.float32),
        "b2": np.zeros(64, dtype=np.float32),
        "wp": np.zeros((NUM_ACTIONS, 64), dtype=np.float32),
        "bp": np.array([2.0] + [-1.0] * 10 + [3.0, 0.0], dtype=np.float32),
        "wv": np.zeros((1, 64), dtype=np.float32),
        "bv": np.zeros(1, dtype=np.float32),
    }
    save_numpy_weights(weights, rl_dir / "policy_weights.npz")
    save_feature_stats(np.zeros(FEATURE_DIM), np.ones(FEATURE_DIM), rl_dir / "feature_stats.json")
    (rl_dir / "metadata.json").write_text(json.dumps({"abstain_threshold": 0.0}), encoding="utf-8")

    repo_root = Path(__file__).resolve().parents[2]
    env = dict(os.environ)
    env.pop("MLFLOW_TRACKING_URI", None)
    env["PYTHONPATH"] = str(repo_root / "src")
    script = (
        "import os, sys; "
        f"os.chdir({str(tmp_path)!r}); "
        "from hai.cli.main import main; "
        f"rc = main(['rl', 'evaluate-router', '--against', 'static,all-experts', "
        f"'--environment', 'orchestration-v1', '--split', 'validation', "
        f"'--config', {str(rl_cfg_path)!r}]); "
        "assert rc == 0; "
        "assert 'torch' not in sys.modules, 'torch must remain unimported'; "
        "assert 'xgboost' not in sys.modules, 'xgboost must remain unimported'; "
        "assert 'sklearn' not in sys.modules, 'sklearn must remain unimported'"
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
    assert payload["results"]["rl-router-v1"]["guard_violations"] == 0
    assert payload["results"]["rl-router-v1"]["corrupt_fault_isolation_rate"] == pytest.approx(1.0)
    assert Path(payload["report_path"]).with_suffix(".json.sha256").is_file()


def test_ppo_training_convergence_and_torch_numpy_equivalence(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch", exc_type=ImportError)
    from hai.reinforcement.policy import (
        load_torch_policy,
        save_rl_policy_artifacts,
    )
    from hai.reinforcement.train import train_ppo_seed

    cfg = {
        **_base_cfg(),
        "bc_warmup_epochs": 0,
        "updates": 25,
        "rollout_episodes_per_update": 48,
        "minibatch_size": 32,
        "ppo_epochs": 4,
        "learning_rate": 0.002,
        "entropy_coef": 0.02,
        "entropy_coef_end": 0.002,
    }
    # Synthetic deterministic 2-family cached pool: symbolic solves kind=0, vision solves kind=1
    mean = np.zeros(FEATURE_DIM, dtype=np.float64)
    std = np.ones(FEATURE_DIM, dtype=np.float64)
    cache_rows = []
    for idx in range(40):
        is_vis = (idx % 2) == 1
        z = [0.0] * FEATURE_DIM
        z[16] = 1.0 if is_vis else -1.0
        z[19] = 1.0 if is_vis else -1.0
        outcomes = {}
        for eid in EXPERT_ORDER:
            if (not is_vis and eid == "symbolic") or (is_vis and eid == "vision-v2"):
                outcomes[eid] = {
                    "status": "ok",
                    "model_version": "mock",
                    "answer": "ok",
                    "raw_confidence": 0.95,
                    "calibrated_confidence": 0.95,
                    "verify_status": "verified" if eid == "symbolic" else "unverified_neural",
                    "verify_strength": "exact" if eid == "symbolic" else "calibrated_model",
                    "active_parameters": 0,
                    "latency_ms": 0.1,
                    "is_correct": True,
                }
            else:
                outcomes[eid] = {
                    "status": "not_applicable",
                    "model_version": "mock",
                    "answer": None,
                    "raw_confidence": None,
                    "calibrated_confidence": 0.0,
                    "verify_status": "not_applicable",
                    "verify_strength": "none",
                    "active_parameters": 0,
                    "latency_ms": 0.05,
                    "is_correct": False,
                }
        cache_rows.append(
            {
                "id": f"synth:{idx}",
                "task_family": "vision" if is_vis else "text",
                "answer": "ok",
                "corrupt": False,
                "relevant_experts": ["vision-v2" if is_vis else "symbolic"],
                "z_clipped": z,
                "ood_score": 1.0,
                "is_shielded": False,
                "expert_outcomes": outcomes,
            }
        )

    net, stats = train_ppo_seed(
        cfg,
        cache_rows,
        mean,
        std,
        seed=1337,
        available_experts={"symbolic", "vision-v2"},
        device="cpu",
    )
    assert stats["final_mean_reward"] > stats["initial_mean_reward"]
    assert stats["final_mean_reward"] > 0.70

    model_dir = tmp_path / "rl-equiv"
    save_rl_policy_artifacts(net, mean, std, {"router_id": "rl-router-v1"}, model_dir)
    np_pol = load_numpy_policy(model_dir)
    pt_pol = load_torch_policy(model_dir, device="cpu")

    test_obs = np.linspace(-0.5, 0.5, OBS_DIM, dtype=np.float32)
    test_mask = np.ones(NUM_ACTIONS, dtype=bool)
    test_mask[3] = False
    np_logits, np_val = np_pol.forward(test_obs, test_mask)
    with torch.no_grad():
        pt_logits, pt_val = pt_pol(
            torch.as_tensor(test_obs).unsqueeze(0),
            torch.as_tensor(test_mask).unsqueeze(0),
        )
    assert np.allclose(np_logits, pt_logits.squeeze(0).numpy(), atol=1e-5)
    assert np.isclose(np_val, float(pt_val.item()), atol=1e-5)

    # Tampered checkpoint.pt fails closed via verify_and_load_checkpoint
    (model_dir / "checkpoint.pt").write_bytes(b"tampered-pt")
    with pytest.raises(CheckpointSecurityError, match="SHA-256 mismatch"):
        load_torch_policy(model_dir, device="cpu")


def test_xgboost_and_rl_end_to_end_roundtrip(tmp_path: Path) -> None:
    pytest.importorskip("torch", exc_type=ImportError)
    pytest.importorskip("xgboost", exc_type=ImportError)
    from hai.reinforcement.train import train_rl_orchestrator

    _, rl_cfg_path = _write_mini_benchmark(tmp_path)
    pool = _make_mock_pool()

    # Build minimal valid router-v4 artifact matching 33 multimodal features
    from hai.routing.router import _MULTIMODAL_FEATURE_ORDER, _save_router_artifact

    r4_dir = tmp_path / "artifacts/routers/router-v4"
    r4_weights = {eid: [0.0] * len(_MULTIMODAL_FEATURE_ORDER) for eid in EXPERT_ORDER}
    r4_weights["symbolic"][0] = 2.0
    r4_art = {
        "schema_version": "3.0",
        "router_id": "router-v4",
        "mode": "multimodal",
        "feature_order": list(_MULTIMODAL_FEATURE_ORDER),
        "feature_mean": [0.0] * (len(_MULTIMODAL_FEATURE_ORDER) - 1),
        "feature_std": [1.0] * (len(_MULTIMODAL_FEATURE_ORDER) - 1),
        "expert_weights": r4_weights,
        "expert_costs": dict(_DEFAULT_EXPERT_COSTS),
        "confidence_threshold": 0.20,
        "cost_weight": 0.15,
        "ood_z_threshold": 12.0,
        "runner_up_margin": 0.0,
        "leakage_free": True,
    }
    _save_router_artifact(r4_art, r4_dir)

    train_summary = train_rl_orchestrator(
        rl_cfg_path,
        tmp_path,
        environment="orchestration-v1",
        experts=pool,
        router_v4_artifact=r4_art,
        require_real_checkpoints=False,
    )
    assert Path(train_summary["cache"]["cache_path"]).with_suffix(".jsonl.sha256").is_file()
    cache_rows, f_mean, f_std, _ = load_orchestration_cache(
        tmp_path / "artifacts/reinforcement/orchestration-v1"
    )
    from hai.evaluation.multimodal_benchmark import read_multimodal_split

    manifest = json.loads(
        (tmp_path / "data/benchmarks/multimodal-routing-v1/manifest.json").read_text(
            encoding="utf-8"
        )
    )
    raw_train = read_multimodal_split(tmp_path, manifest, "train")
    for c_row, raw_row in zip(cache_rows, raw_train, strict=True):
        expected_z, _, _ = extract_standardized_input(raw_row["prompt"], f_mean, f_std, 12.0)
        assert np.array_equal(np.asarray(c_row["z_clipped"], dtype=np.float32), expected_z)
    assert Path(train_summary["xgboost"]["artifact_dir"], "xgb_router.json.sha256").is_file()
    assert Path(train_summary["rl_router"]["artifact_dir"], "checkpoint.pt.sha256").is_file()
    assert Path(train_summary["rl_router"]["artifact_dir"], "policy_weights.npz.sha256").is_file()
    write_sha256_sidecar(Path(train_summary["validation_evaluation"]["report_path"]))

    test_report = evaluate_rl_orchestration(
        rl_cfg_path,
        tmp_path,
        environment="orchestration-v1",
        split="test",
        against=("static", "router-v4", "xgboost", "all-experts"),
        experts=pool,
        router_v4_artifact=r4_art,
        require_real_checkpoints=False,
    )
    for key in ("rl-router-v1", "static", "router-v4", "xgboost", "all-experts"):
        assert key in test_report["results"]
    assert test_report["results"]["rl-router-v1"]["guard_violations"] == 0
    assert test_report["results"]["rl-router-v1"]["corrupt_fault_isolation_rate"] == pytest.approx(
        1.0
    )
    assert Path(test_report["report_path"]).with_suffix(".json.sha256").is_file()
