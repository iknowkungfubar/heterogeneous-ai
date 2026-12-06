from __future__ import annotations

import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from hai.common.schema import EvidenceRef, ExpertResult
from hai.data.pipeline import FASHION_MNIST_CLASSES, _pack_fsdd_split, _save_npz, sha256_file
from hai.evaluation.benchmark import generate_benchmark
from hai.evaluation.multimodal_benchmark import (
    MultimodalBenchmarkError,
    build_multimodal_benchmark,
    verify_multimodal_benchmark,
)
from hai.evaluation.multimodal_system import evaluate_multimodal_system
from hai.experts.protocol import _parse_modality_payload, core_experts
from hai.routing.router import (
    extract_multimodal_features,
    load_router_artifact,
    route_prompt_with_artifact,
    train_multimodal_router,
)
from hai.verification.layer import evidence_hierarchy_consensus, verify_inference_result


def _sine_clip(freq_hz: float, samples: int = 2400, sr: int = 8000) -> np.ndarray:
    t = np.arange(samples, dtype=np.float32) / float(sr)
    env = np.hanning(samples).astype(np.float32)
    return (0.45 * env * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)


def _setup_synthetic_multimodal_repo(
    root: Path,
) -> tuple[Path, Path, Path, dict[str, dict[str, str]]]:
    # 1. Core-v3 synthetic benchmark
    core_cfg = root / "configs/benchmarks/core-v3.yaml"
    core_cfg.parent.mkdir(parents=True, exist_ok=True)
    core_cfg.write_text(
        yaml.safe_dump(
            {
                "id": "core-objective-v3",
                "version": 3,
                "split_seed": 2027,
                "samples_per_category": 4,
                "train_samples_per_category": 4,
                "validation_samples_per_category": 4,
                "test_samples_per_category": 4,
                "categories": {
                    "arithmetic": True,
                    "linear_equations": True,
                    "boolean_logic": True,
                    "constraints": True,
                    "graph_paths": True,
                    "deterministic_sequences": True,
                    "language_classification": True,
                    "story_comprehension": True,
                    "word_problems": True,
                },
            }
        ),
        encoding="utf-8",
    )
    generate_benchmark(core_cfg, root)

    # 2. GNN-v2 config
    gnn_cfg = root / "configs/models/gnn-v2.yaml"
    gnn_cfg.parent.mkdir(parents=True, exist_ok=True)
    gnn_cfg.write_text(
        yaml.safe_dump(
            {
                "id": "gnn-v2",
                "task_type": "inductive_relational",
                "initialization": "random",
                "seed": 1337,
                "seeds": [1337],
                "train_graphs": 8,
                "validation_graphs": 4,
                "test_graphs": 4,
                "nodes_per_graph": [6, 8],
                "edge_probability": 0.3,
                "feature_dim": 8,
                "hidden_dim": 16,
                "layers": 2,
                "classes": 4,
                "label_noise": 0.0,
                "batch_size": 4,
                "epochs": 2,
                "learning_rate": 0.003,
                "bootstrap_iterations": 10,
                "output_dir": "artifacts/gnn/gnn-v2",
            }
        ),
        encoding="utf-8",
    )

    # 3. Fashion-MNIST synthetic .npz splits
    fmnist_dir = root / "data/processed/fashion-mnist-v1"
    fmnist_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(101)
    fmnist_processed: dict[str, Any] = {}
    for split_name, n_items in (
        ("train", 30),
        ("validation", 20),
        ("validation_cal", 10),
        ("validation_eval", 10),
        ("test", 20),
    ):
        imgs = np.zeros((n_items, 28, 28), dtype=np.uint8)
        lbls = np.arange(n_items, dtype=np.int64) % 10
        for i, c in enumerate(lbls.tolist()):
            imgs[i, :, :] = int(15 + c * 20)
            imgs[i, c : c + 4, c : c + 4] = 250
        ids = np.array([f"fm-{split_name}-{i:03d}" for i in range(n_items)])
        sp_path = fmnist_dir / f"{split_name}.npz"
        digest = _save_npz(sp_path, images=imgs, labels=lbls, ids=ids)
        fmnist_processed[split_name] = {
            "path": str(sp_path.relative_to(root)),
            "sha256": digest,
            "records": n_items,
        }
    fmnist_manifest = root / "data/manifests/fashion-mnist-v1.yaml"
    fmnist_manifest.parent.mkdir(parents=True, exist_ok=True)
    fmnist_manifest.write_text(
        yaml.safe_dump(
            {
                "dataset_id": "fashion-mnist-v1",
                "class_names": list(FASHION_MNIST_CLASSES),
                "processed": fmnist_processed,
            }
        ),
        encoding="utf-8",
    )

    # 4. FSDD synthetic speaker-disjoint .npz splits
    fsdd_dir = root / "data/processed/fsdd-v1"
    fsdd_dir.mkdir(parents=True, exist_ok=True)
    fsdd_processed: dict[str, Any] = {}
    spk_map = {
        "train": "spk_train",
        "validation_cal": "spk_val",
        "validation_eval": "spk_val",
        "test": "spk_test",
    }
    split_items: dict[str, list[tuple[str, int, str, np.ndarray]]] = {}
    for split_name in ("train", "validation_cal", "validation_eval", "test"):
        spk = spk_map[split_name]
        items: list[tuple[str, int, str, np.ndarray]] = []
        for rep in range(2):
            for d in range(10):
                wav = _sine_clip(300.0 + d * 70.0 + rep * 10.0, samples=2400)
                items.append((f"fsdd-{d}_{spk}_{split_name}_{rep}", d, spk, wav))
        split_items[split_name] = items
    split_items["validation"] = split_items["validation_cal"] + split_items["validation_eval"]
    for split_name in ("train", "validation", "validation_cal", "validation_eval", "test"):
        sp_path = fsdd_dir / f"{split_name}.npz"
        digest = _pack_fsdd_split(split_items[split_name], sp_path)
        fsdd_processed[split_name] = {
            "path": str(sp_path.relative_to(root)),
            "sha256": digest,
            "records": len(split_items[split_name]),
            "speakers": sorted({it[2] for it in split_items[split_name]}),
        }
    fsdd_manifest = root / "data/manifests/fsdd-v1.yaml"
    fsdd_manifest.write_text(
        yaml.safe_dump(
            {
                "dataset_id": "fsdd-v1",
                "sample_rate": 8000,
                "source_overlap_with_train": False,
                "processed": fsdd_processed,
            }
        ),
        encoding="utf-8",
    )
    del rng

    mm_cfg = root / "configs/benchmarks/multimodal-routing-v1.yaml"
    mm_cfg.write_text(
        yaml.safe_dump(
            {
                "id": "multimodal-routing-v1",
                "version": 1,
                "seed": 2027,
                "output_dir": "data/benchmarks/multimodal-routing-v1",
                "core_manifest": "data/manifests/core-objective-v3.yaml",
                "gnn_config": "configs/models/gnn-v2.yaml",
                "fashion_mnist_manifest": "data/manifests/fashion-mnist-v1.yaml",
                "fsdd_manifest": "data/manifests/fsdd-v1.yaml",
                "train_per_family": 18,
                "validation_cal_per_family": 9,
                "validation_eval_per_family": 9,
                "test_per_family": 18,
                "validation_corrupt_count": 15,
                "test_corrupt_count": 15,
                "sample_rate": 8000,
                "min_digits": 2,
                "max_digits": 4,
                "min_silence_ms": 40,
                "max_silence_ms": 80,
            }
        ),
        encoding="utf-8",
    )

    router_cfg = root / "configs/routing/router-v4.yaml"
    router_cfg.parent.mkdir(parents=True, exist_ok=True)
    router_cfg.write_text(
        yaml.safe_dump(
            {
                "id": "router-v4",
                "mode": "multimodal",
                "output_dir": "artifacts/routers/router-v4",
                "confidence_threshold": 0.40,
                "cost_weight": 0.15,
                "ood_z_threshold": 8.0,
                "leakage_free": True,
            }
        ),
        encoding="utf-8",
    )

    suite_cfg = root / "configs/ablation/multimodal-routing-v1.yaml"
    suite_cfg.parent.mkdir(parents=True, exist_ok=True)
    suite_cfg.write_text(
        yaml.safe_dump(
            {
                "id": "multimodal-routing-v1",
                "benchmark": "multimodal-routing-v1",
                "benchmark_config": "configs/benchmarks/multimodal-routing-v1.yaml",
                "router_dir": "artifacts/routers/router-v4",
                "core_calibrator_artifact": "artifacts/calibration/calibrator-v3.json",
                "multimodal_calibrator_artifact": "artifacts/calibration/calibrator-v4.json",
                "require_real_checkpoints_on_test": False,
                "router_confidence_threshold": 0.40,
                "consensus_confidence_threshold": 0.20,
                "cost_weight": 0.15,
                "expensive_cost_threshold": 0.25,
                "bootstrap_seeds": [1337, 2027],
                "bootstrap_iterations": 50,
                "variants": ["multimodal-router", "modality-rule", "all-experts"],
            }
        ),
        encoding="utf-8",
    )
    return mm_cfg, router_cfg, suite_cfg, {"sha": {"core": sha256_file(core_cfg)}}


class _SyntheticOracleExpert:
    def __init__(
        self,
        expert_id: str,
        *,
        expected_modality: str,
        active_parameters: int,
        answer_lookup: dict[str, Any],
        calibrated: bool = True,
    ) -> None:
        self.expert_id = expert_id
        self.model_version = f"{expert_id}-synth"
        self._expected_modality = expected_modality
        self._active_parameters = active_parameters
        self._answer_lookup = answer_lookup
        self._calibrated = calibrated

    def answer(self, task_id: str, prompt: str) -> ExpertResult:
        t0 = time.perf_counter()
        if self._expected_modality == "__text__":
            if prompt.strip().startswith("{"):
                return ExpertResult(
                    schema_version="1.0",
                    task_id=task_id,
                    expert_id=self.expert_id,
                    model_version=self.model_version,
                    answer=None,
                    evidence=[EvidenceRef("not_applicable", task_id, {"reason": "json"})],
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    status="not_applicable",
                    metadata={"active_parameters": 0},
                )
            return ExpertResult(
                schema_version="1.0",
                task_id=task_id,
                expert_id=self.expert_id,
                model_version=self.model_version,
                answer=None,
                evidence=[EvidenceRef("abstain", task_id, {"reason": "uncalibrated text stub"})],
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                status="abstain",
                metadata={"active_parameters": self._active_parameters},
            )
        kind, payload = _parse_modality_payload(prompt, self._expected_modality)
        if kind == "not_applicable":
            return ExpertResult(
                schema_version="1.0",
                task_id=task_id,
                expert_id=self.expert_id,
                model_version=self.model_version,
                answer=None,
                evidence=[EvidenceRef("not_applicable", task_id, {"reason": str(payload)})],
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                status="not_applicable",
                metadata={"active_parameters": 0},
            )
        if kind == "error":
            return ExpertResult(
                schema_version="1.0",
                task_id=task_id,
                expert_id=self.expert_id,
                model_version=self.model_version,
                answer=None,
                evidence=[EvidenceRef("error", task_id, {"reason": str(payload)})],
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                status="error",
                metadata={"active_parameters": self._active_parameters},
            )

        # Structural validation matching Stage 3 adapters
        if self._expected_modality == "graph":
            feats = np.asarray(payload["features"], dtype=np.float32)
            adj = np.asarray(payload["adjacency"], dtype=np.float32)
            tnode = payload.get("target_node")
            if (
                feats.ndim != 2
                or adj.ndim != 2
                or adj.shape != (feats.shape[0], feats.shape[0])
                or not np.isfinite(feats).all()
                or (tnode is not None and not (0 <= int(tnode) < feats.shape[0]))
            ):
                return ExpertResult(
                    schema_version="1.0",
                    task_id=task_id,
                    expert_id=self.expert_id,
                    model_version=self.model_version,
                    answer=None,
                    evidence=[EvidenceRef("error", task_id, {"reason": "bad graph"})],
                    status="error",
                    metadata={"active_parameters": self._active_parameters},
                )
        elif self._expected_modality == "vision":
            img = np.asarray(payload["image"], dtype=np.float32)
            if img.ndim != 2 or img.shape != (28, 28) or not np.isfinite(img).all():
                return ExpertResult(
                    schema_version="1.0",
                    task_id=task_id,
                    expert_id=self.expert_id,
                    model_version=self.model_version,
                    answer=None,
                    evidence=[EvidenceRef("error", task_id, {"reason": "bad vision"})],
                    status="error",
                    metadata={"active_parameters": self._active_parameters},
                )
        elif self._expected_modality == "visual_qa":
            img = np.asarray(payload["image"], dtype=np.float32)
            q = payload.get("question", "")
            if (
                img.ndim != 2
                or img.shape != (56, 56)
                or not np.isfinite(img).all()
                or not isinstance(q, str)
                or not q.strip()
            ):
                return ExpertResult(
                    schema_version="1.0",
                    task_id=task_id,
                    expert_id=self.expert_id,
                    model_version=self.model_version,
                    answer=None,
                    evidence=[EvidenceRef("error", task_id, {"reason": "bad vqa"})],
                    status="error",
                    metadata={"active_parameters": self._active_parameters},
                )
        elif self._expected_modality in {"audio", "speech_asr"}:
            wav = np.asarray(payload["waveform"], dtype=np.float32)
            if wav.ndim != 1 or wav.shape[0] < 16 or not np.isfinite(wav).all():
                return ExpertResult(
                    schema_version="1.0",
                    task_id=task_id,
                    expert_id=self.expert_id,
                    model_version=self.model_version,
                    answer=None,
                    evidence=[EvidenceRef("error", task_id, {"reason": "bad waveform"})],
                    status="error",
                    metadata={"active_parameters": self._active_parameters},
                )
            # audio-v2 is accurate only on short single-digit clips (< 0.55s);
            # speech-asr-v2 is accurate only on multi-digit utterances (>= 0.55s).
            dur = wav.shape[0] / float(payload.get("sample_rate", 8000))
            if self._expected_modality == "audio" and dur >= 0.55:
                ans = "9"
                conf = 0.95
                return ExpertResult(
                    schema_version="1.0",
                    task_id=task_id,
                    expert_id=self.expert_id,
                    model_version=self.model_version,
                    answer=ans,
                    raw_score=conf,
                    raw_confidence=conf,
                    calibrated_confidence=conf if self._calibrated else None,
                    evidence=[EvidenceRef("synth", task_id, {})],
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    metadata={"active_parameters": self._active_parameters},
                )
            if self._expected_modality == "speech_asr" and dur < 0.55:
                ans = "9 9"
                conf = 0.30
                return ExpertResult(
                    schema_version="1.0",
                    task_id=task_id,
                    expert_id=self.expert_id,
                    model_version=self.model_version,
                    answer=ans,
                    raw_score=conf,
                    raw_confidence=conf,
                    calibrated_confidence=conf if self._calibrated else None,
                    evidence=[EvidenceRef("synth", task_id, {})],
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    metadata={"active_parameters": self._active_parameters},
                )
            if self._expected_modality == "speech_asr":
                h = sum(map(ord, task_id))
                conf = 0.55 + 0.03 * (h % 5)
                ans = "0 0" if (h % 3 == 0) else self._answer_lookup.get(prompt, "unknown")
                return ExpertResult(
                    schema_version="1.0",
                    task_id=task_id,
                    expert_id=self.expert_id,
                    model_version=self.model_version,
                    answer=ans,
                    raw_score=conf,
                    raw_confidence=conf,
                    calibrated_confidence=conf if self._calibrated else None,
                    evidence=[EvidenceRef("synth", task_id, {})],
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    metadata={"active_parameters": self._active_parameters},
                )

        ans = self._answer_lookup.get(prompt, "unknown")
        conf = 0.85
        return ExpertResult(
            schema_version="1.0",
            task_id=task_id,
            expert_id=self.expert_id,
            model_version=self.model_version,
            answer=ans,
            raw_score=conf,
            raw_confidence=conf,
            calibrated_confidence=conf if self._calibrated else None,
            evidence=[EvidenceRef("synth", task_id, {})],
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            metadata={"active_parameters": self._active_parameters},
        )


def test_multimodal_features_zero_leakage() -> None:
    wav = _sine_clip(440.0, samples=2400).tolist()
    payload = json.dumps({"waveform": wav, "sample_rate": 8000})
    f1 = extract_multimodal_features(
        {
            "category": "audio_digit",
            "modality": "audio",
            "task_family": "audio_digit",
            "prompt": payload,
        }
    )
    f2 = extract_multimodal_features(
        {
            "category": "speech_asr",
            "modality": "speech_asr",
            "task_family": "speech_asr",
            "prompt": payload,
        }
    )
    f3 = extract_multimodal_features(payload)
    assert f1 == f2 == f3
    assert all(math.isfinite(v) for v in f1.values())
    assert f1["has_waveform_key"] == 1.0
    assert f1["has_image_key"] == 0.0


def test_multimodal_router_separates_audio_from_asr_and_abstains_on_corrupt(
    tmp_path: Path,
) -> None:
    short_wav = _sine_clip(400.0, samples=2400)
    gap = np.zeros(640, dtype=np.float32)
    long_wav = np.concatenate(
        [
            _sine_clip(350.0, 2200),
            gap,
            _sine_clip(550.0, 2200),
            gap,
            _sine_clip(750.0, 2200),
        ]
    )

    short_prompt = json.dumps(
        {"waveform": [round(float(x), 4) for x in short_wav], "sample_rate": 8000}
    )
    long_prompt = json.dumps(
        {"waveform": [round(float(x), 4) for x in long_wav], "sample_rate": 8000}
    )

    f_short = extract_multimodal_features(short_prompt)
    f_long = extract_multimodal_features(long_prompt)
    assert f_short["waveform_duration_sec"] < 0.5
    assert f_long["waveform_duration_sec"] > 0.9
    assert f_long["waveform_active_segments_norm"] > f_short["waveform_active_segments_norm"]

    # NaN / malformed JSON / OOD probe must trigger finite high-z sentinel and abstain cleanly
    f_nan = extract_multimodal_features('{"waveform": [NaN, 0.1, 0.2], "sample_rate": 8000}')
    assert math.isfinite(f_nan["waveform_duration_sec"])
    assert f_nan["waveform_duration_sec"] >= 100.0

    f_trunc = extract_multimodal_features('{"waveform": [0.1, 0.2')
    assert f_trunc["is_json_payload"] == 1.0
    assert f_trunc["is_valid_json"] == 0.0

    artifact = {
        "schema_version": "3.0",
        "router_id": "router-v4",
        "mode": "multimodal",
        "feature_order": list(extract_multimodal_features("hi")),
        "feature_mean": [0.0] * (len(extract_multimodal_features("hi")) - 1),
        "feature_std": [1.0] * (len(extract_multimodal_features("hi")) - 1),
        "expert_weights": {
            "audio-v2": [0.0] * len(extract_multimodal_features("hi")),
        },
        "expert_costs": {"audio-v2": 0.18},
        "confidence_threshold": 0.4,
        "cost_weight": 0.15,
        "ood_z_threshold": 8.0,
    }
    assert route_prompt_with_artifact(artifact, '{"waveform": [0.1')["selected_expert"] == "abstain"
    assert (
        route_prompt_with_artifact(artifact, '{"waveform": [NaN]}')['selected_expert'] == "abstain"
    )
    assert route_prompt_with_artifact(artifact, "?" * 2500)["selected_expert"] == "abstain"


def test_evaluation_md_section1_preserves_exact_formalized_confidence() -> None:
    prompt = "Maya bought 4 boxes with 5 items each and gave 2 away. How many items remain?"
    res = ExpertResult(
        schema_version="1.0",
        task_id="wp-test",
        expert_id="neuro-symbolic",
        model_version="neuro-symbolic-v3",
        answer="18",
        raw_score=0.73,
        raw_confidence=0.73,
        metadata={"formal_op": "arithmetic", "formal_expr": "4 * 5 - 2"},
    )
    chk = verify_inference_result(prompt, res)
    assert chk.passed is True
    assert chk.strength == "exact_formalized"

    # Legacy default keeps 1.0 for backward compatibility; P25 flag preserves calibrated score
    legacy_dec = evidence_hierarchy_consensus([(res, chk, 0.68)], confidence_threshold=0.5)
    assert legacy_dec["confidence"] == 1.0

    p25_dec = evidence_hierarchy_consensus(
        [(res, chk, 0.68)], confidence_threshold=0.5, preserve_formalized_confidence=True
    )
    assert p25_dec["status"] == "verified"
    assert p25_dec["strength"] == "exact_formalized"
    assert p25_dec["confidence"] == pytest.approx(0.68)


def test_multimodal_benchmark_and_system_orchestration_end_to_end(tmp_path: Path) -> None:
    mm_cfg, router_cfg, suite_cfg, _ = _setup_synthetic_multimodal_repo(tmp_path)
    summary = build_multimodal_benchmark(mm_cfg, tmp_path)
    assert summary["source_overlap_with_train"] is False
    assert summary["untagged_prompts"] is True
    assert summary["split_counts"] == {
        "train": 108,
        "validation_cal": 54,
        "validation_eval": 69,
        "test": 123,
    }
    with pytest.raises(MultimodalBenchmarkError, match="refusing to overwrite"):
        build_multimodal_benchmark(mm_cfg, tmp_path, overwrite=False)

    ver = verify_multimodal_benchmark(mm_cfg, tmp_path)
    assert ver["ok"] is True

    # Build lookup oracle from generated records for Stage 3 mock adapters
    out_dir = tmp_path / "data/benchmarks/multimodal-routing-v1"
    answer_lookup: dict[str, Any] = {}
    core_train_records: list[dict[str, Any]] = []
    for sp in ("train", "validation_cal", "validation_eval", "test"):
        for line in (out_dir / f"{sp}.jsonl").read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            if not rec.get("corrupt", False):
                answer_lookup[rec["prompt"]] = rec["answer"]
            if sp == "train" and rec["task_family"] == "text_core":
                core_train_records.append(
                    {
                        "id": rec["source_id"],
                        "category": rec["source_category"],
                        "prompt": rec["prompt"],
                        "answer": rec["answer"],
                    }
                )

    experts = core_experts(train_records=core_train_records)
    # Give core neural stubs realistic high active parameter counts for cost/parameter verification
    for eid in ("transformer-mla", "mamba2-ssd", "hybrid-8-1"):
        experts[eid] = _SyntheticOracleExpert(
            eid, expected_modality="__text__", active_parameters=30_000_000, answer_lookup={}
        )
    experts["gnn-v2"] = _SyntheticOracleExpert(
        "gnn-v2", expected_modality="graph", active_parameters=51_524, answer_lookup=answer_lookup
    )
    experts["vision-v2"] = _SyntheticOracleExpert(
        "vision-v2",
        expected_modality="vision",
        active_parameters=589_802,
        answer_lookup=answer_lookup,
    )
    experts["visual-fusion-v2"] = _SyntheticOracleExpert(
        "visual-fusion-v2",
        expected_modality="visual_qa",
        active_parameters=1_916_752,
        answer_lookup=answer_lookup,
    )
    experts["audio-v2"] = _SyntheticOracleExpert(
        "audio-v2",
        expected_modality="audio",
        active_parameters=803_946,
        answer_lookup=answer_lookup,
    )
    experts["speech-asr-v2"] = _SyntheticOracleExpert(
        "speech-asr-v2",
        expected_modality="speech_asr",
        active_parameters=802_924,
        answer_lookup=answer_lookup,
        calibrated=False,
    )

    train_res = train_multimodal_router(
        router_cfg, mm_cfg, tmp_path, split="train", experts=experts
    )
    assert train_res["leakage_free"] is True
    assert len(train_res["experts"]) == 11
    router_art = load_router_artifact(tmp_path / "artifacts/routers/router-v4")
    assert router_art["mode"] == "multimodal"

    val_report = evaluate_multimodal_system(
        suite_cfg,
        tmp_path,
        suite="multimodal-routing-validation",
        experts=experts,
    )
    assert val_report["results"]["multimodal-router"]["corrupt_fault_isolation_rate"] == 1.0
    assert (tmp_path / "artifacts/calibration/calibrator-v4.json.sha256").is_file()

    test_report = evaluate_multimodal_system(
        suite_cfg,
        tmp_path,
        suite="multimodal-routing-test",
        experts=experts,
    )
    mr = test_report["results"]["multimodal-router"]
    rule = test_report["results"]["modality-rule"]
    all_exp = test_report["results"]["all-experts"]

    assert mr["task_accuracy"] > rule["task_accuracy"]
    assert mr["cost_adjusted_utility"] > rule["cost_adjusted_utility"]
    assert mr["calls_per_request"] < all_exp["calls_per_request"] / 5.0
    assert mr["mean_active_parameters"] < all_exp["mean_active_parameters"] / 4.0
    assert mr["irrelevant_expensive_call_rate"] < 0.05
    assert mr["corrupt_fault_isolation_rate"] == 1.0
    gate = test_report["gate_evaluation"]
    assert gate["beats_modality_rule_paired_95ci"] is True
    assert gate["paired_accuracy_delta_vs_modality_rule_95ci"][0] > 0.0
    assert gate["beats_modality_rule_utility"] is True
    assert gate["within_2pp_of_all_experts"] is True
    assert gate["calls_reduction_ge_5x"] is True
    assert gate["active_params_reduction_ge_4x"] is True
    assert gate["irrelevant_expensive_call_rate_lt_5pct"] is True
    assert gate["corrupt_fault_isolation_100pct"] is True
    assert gate["all_adr0008_gates_passed"] is True


def test_p25_cli_lazy_imports_and_help() -> None:
    src_dir = str(Path(__file__).resolve().parents[2] / "src")
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                f"import sys; sys.path.insert(0, {src_dir!r}); "
                "import hai.cli.main as m; "
                "assert 'torch' not in sys.modules; "
                "print('ok')"
            ),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert proc.stdout.strip() == "ok"


def test_torch_guard_placeholder_for_ci_parity() -> None:
    torch = pytest.importorskip("torch", exc_type=ImportError)
    assert torch.is_tensor(torch.zeros(1))
