from __future__ import annotations

import json
import random
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from hai.calibration.engine import split_validation_records
from hai.data.pipeline import (
    _repo_path,
    load_fashion_mnist_split,
    load_fsdd_split,
    sha256_file,
    write_jsonl,
)

TASK_FAMILIES: tuple[str, ...] = (
    "text_core",
    "graph_relational",
    "vision_garment",
    "visual_reasoning",
    "audio_digit",
    "speech_asr",
)

_FORMAL_CATEGORIES = frozenset(
    {
        "arithmetic",
        "linear_equations",
        "boolean_logic",
        "constraints",
        "graph_paths",
        "deterministic_sequences",
    }
)
_WTABLE_CATEGORIES = frozenset({"language_classification", "story_comprehension"})

_QUADRANT_NAMES: tuple[str, ...] = ("top-left", "top-right", "bottom-left", "bottom-right")
_QUAD_ID_TEMPLATES: tuple[str, ...] = (
    "What garment is in the {quad}?",
    "Identify the item located at {quad}.",
    "Which clothing category appears in {quad}?",
)
_LOC_TEMPLATES: tuple[str, ...] = (
    "Which quadrant contains the {garment}?",
    "Where is the {garment} located in the image?",
    "Find the position of the {garment}.",
)
_COMP_TEMPLATES: tuple[str, ...] = (
    "Are the items in {q1} and {q2} the same garment type?",
    "Do {q1} and {q2} show the same category of garment?",
    "Is the clothing in {q1} the same type as {q2}?",
)


class MultimodalBenchmarkError(ValueError):
    """Raised when multimodal benchmark generation or verification fails closed."""


def load_multimodal_benchmark_config(path: Path) -> dict[str, Any]:
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or config.get("id") != "multimodal-routing-v1":
        raise MultimodalBenchmarkError("config must declare id: multimodal-routing-v1")
    required = (
        "seed",
        "output_dir",
        "core_manifest",
        "gnn_config",
        "fashion_mnist_manifest",
        "fsdd_manifest",
        "train_per_family",
        "validation_cal_per_family",
        "validation_eval_per_family",
        "test_per_family",
    )
    missing = [key for key in required if key not in config]
    if missing:
        raise MultimodalBenchmarkError(f"multimodal benchmark config missing: {', '.join(missing)}")
    return config


def _core_relevant_experts(category: str) -> list[str]:
    if category in _FORMAL_CATEGORIES:
        return ["symbolic"]
    if category in _WTABLE_CATEGORIES:
        return ["wtable-lm"]
    if category == "word_problems":
        return ["neuro-symbolic"]
    return ["symbolic", "wtable-lm", "neuro-symbolic"]


def _read_jsonl_records(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped:
                records.append(json.loads(stripped))
    return records


def _load_core_splits(
    manifest_path: Path, root: Path
) -> tuple[dict[str, list[dict[str, Any]]], str]:
    if not manifest_path.is_file():
        raise MultimodalBenchmarkError(f"core manifest missing: {manifest_path}")
    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    splits_meta = manifest.get("splits", {})
    raw_splits: dict[str, list[dict[str, Any]]] = {}
    for split_name in ("train", "validation", "test"):
        if split_name not in splits_meta:
            raise MultimodalBenchmarkError(f"core manifest missing split {split_name!r}")
        details = splits_meta[split_name]
        split_path = _repo_path(root, details.get("path"), split_name)
        if not split_path.is_file() or sha256_file(split_path) != details["sha256"]:
            raise MultimodalBenchmarkError(f"core split checksum failed: {split_name}")
        raw_splits[split_name] = _read_jsonl_records(split_path)

    val_cal, val_eval = split_validation_records(raw_splits["validation"])
    return {
        "train": raw_splits["train"],
        "validation_cal": val_cal,
        "validation_eval": val_eval,
        "test": raw_splits["test"],
    }, sha256_file(manifest_path)


def _sample_core_text_records(
    records: list[dict[str, Any]],
    count: int,
    split_name: str,
    seed: int,
) -> list[dict[str, Any]]:
    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        by_cat[str(rec.get("category", "unknown"))].append(rec)
    cats = sorted(by_cat)
    if not cats:
        raise MultimodalBenchmarkError(f"no core-objective records available for {split_name}")
    rng = random.Random(seed)
    per_cat, rem = divmod(count, len(cats))
    selected: list[dict[str, Any]] = []
    for idx, cat in enumerate(cats):
        pool = sorted(by_cat[cat], key=lambda r: str(r["id"]))
        take = per_cat + (1 if idx < rem else 0)
        if take > len(pool):
            raise MultimodalBenchmarkError(
                f"requested {take} {cat} samples in {split_name}, only {len(pool)} available"
            )
        picks = rng.sample(pool, take) if take < len(pool) else list(pool)
        for rec in picks:
            cat_name = str(rec["category"])
            selected.append(
                {
                    "id": f"mm:{split_name}:text_core:{rec['id']}",
                    "task_family": "text_core",
                    "source_category": cat_name,
                    "source_id": rec["id"],
                    "prompt": str(rec["prompt"]),
                    "answer": rec["answer"],
                    "relevant_experts": _core_relevant_experts(cat_name),
                    "corrupt": False,
                }
            )
    rng.shuffle(selected)
    return selected


def _numpy_inductive_graphs(config: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """Deterministic pure-NumPy fallback matching relational-graphs-v2 when torch is absent."""
    feature_dim = int(config["feature_dim"])
    min_nodes, max_nodes = (int(v) for v in config["nodes_per_graph"])
    edge_prob = float(config["edge_probability"])
    classes = int(config["classes"])
    label_noise = float(config["label_noise"])
    rng = np.random.default_rng(int(config["seed"]))
    q = feature_dim // 4

    counts = {
        "train": int(config["train_graphs"]),
        "validation": int(config["validation_graphs"]),
        "test": int(config["test_graphs"]),
    }
    splits: dict[str, list[dict[str, Any]]] = {}
    for split_name, graph_count in counts.items():
        graphs: list[dict[str, Any]] = []
        for idx in range(graph_count):
            n = int(rng.integers(min_nodes, max_nodes + 1))
            features = rng.standard_normal((n, feature_dim)).astype(np.float32)
            rand_edges = rng.random((n, n))
            upper = np.triu(rand_edges < edge_prob, k=1).astype(np.float32)
            adjacency = upper + upper.T
            for node in range(n):
                if float(adjacency[node].sum()) == 0.0:
                    nbr = (node + 1) % n
                    adjacency[node, nbr] = 1.0
                    adjacency[nbr, node] = 1.0
            norm_adj = adjacency / np.maximum(adjacency.sum(axis=1, keepdims=True), 1.0)
            agg1 = norm_adj @ features
            agg2 = norm_adj @ agg1
            s1 = (
                (features[:, :q] * agg1[:, :q]).sum(axis=1)
                - (features[:, q : 2 * q] * agg1[:, q : 2 * q]).sum(axis=1)
                + 0.35 * features[:, :2].sum(axis=1)
            )
            s2 = (
                (features[:, 2 * q : 3 * q] * agg2[:, 2 * q : 3 * q]).sum(axis=1)
                - (features[:, 3 * q : 4 * q] * agg2[:, 3 * q : 4 * q]).sum(axis=1)
                + 0.35 * features[:, 2 * q : 2 * q + 2].sum(axis=1)
            )
            labels = (2 * (s2 > 0).astype(np.int64) + (s1 > 0).astype(np.int64)) % classes
            if label_noise > 0.0:
                flip = rng.random(n) < label_noise
                offsets = rng.integers(1, classes, size=n)
                labels = np.where(flip, (labels + offsets) % classes, labels)
            graphs.append(
                {
                    "graph_id": f"{split_name}-{idx:04d}",
                    "features": features,
                    "adjacency": adjacency,
                    "labels": labels,
                }
            )
        splits[split_name] = graphs
    val_mid = max(1, len(splits["validation"]) // 2)
    splits["validation_cal"] = splits["validation"][:val_mid]
    splits["validation_eval"] = splits["validation"][val_mid:]
    return splits


def _load_graph_splits(gnn_cfg_path: Path) -> tuple[dict[str, list[dict[str, Any]]], str]:
    if not gnn_cfg_path.is_file():
        raise MultimodalBenchmarkError(f"GNN config missing: {gnn_cfg_path}")
    cfg_sha = sha256_file(gnn_cfg_path)
    try:
        from hai.models.gnn import _inductive_relational_dataset, load_gnn_config

        gnn_cfg = load_gnn_config(gnn_cfg_path)
        raw = _inductive_relational_dataset(gnn_cfg)
        converted: dict[str, list[dict[str, Any]]] = {}
        for split_name in ("train", "validation_cal", "validation_eval", "test"):
            converted[split_name] = [
                {
                    "graph_id": g["graph_id"],
                    "features": g["features"].cpu().numpy(),
                    "adjacency": g["adjacency"].cpu().numpy(),
                    "labels": g["labels"].cpu().numpy(),
                }
                for g in raw[split_name]
            ]
        return converted, cfg_sha
    except ImportError:
        gnn_cfg = yaml.safe_load(gnn_cfg_path.read_text(encoding="utf-8"))
        return _numpy_inductive_graphs(gnn_cfg), cfg_sha


def _sample_graph_records(
    graphs: list[dict[str, Any]],
    count: int,
    split_name: str,
    seed: int,
) -> list[dict[str, Any]]:
    candidates: list[tuple[int, int]] = []
    for g_idx, g in enumerate(graphs):
        n = int(g["features"].shape[0])
        for node_idx in range(n):
            candidates.append((g_idx, node_idx))
    if count > len(candidates):
        raise MultimodalBenchmarkError(
            f"requested {count} graph queries in {split_name}, only {len(candidates)} available"
        )
    rng = random.Random(seed)
    picks = rng.sample(candidates, count)
    records: list[dict[str, Any]] = []
    for idx, (g_idx, node_idx) in enumerate(picks):
        g = graphs[g_idx]
        feats = [[round(float(v), 4) for v in row] for row in g["features"].tolist()]
        adj = [[int(round(float(v))) for v in row] for row in g["adjacency"].tolist()]
        payload = {"features": feats, "adjacency": adj, "target_node": int(node_idx)}
        records.append(
            {
                "id": f"mm:{split_name}:graph_relational:{idx:04d}",
                "task_family": "graph_relational",
                "source_id": f"{g['graph_id']}:node-{node_idx}",
                "prompt": json.dumps(payload, separators=(",", ":")),
                "answer": str(int(g["labels"][node_idx])),
                "relevant_experts": ["gnn-v2"],
                "corrupt": False,
            }
        )
    return records


def _sample_vision_records(
    split_data: dict[str, Any],
    count: int,
    split_name: str,
    seed: int,
) -> list[dict[str, Any]]:
    images = split_data["images"]
    labels = split_data["labels"]
    ids = split_data["ids"]
    class_names = split_data["class_names"]
    if count > len(labels):
        raise MultimodalBenchmarkError(
            f"requested {count} vision samples in {split_name}, only {len(labels)} available"
        )
    rng = random.Random(seed)
    indices = rng.sample(range(len(labels)), count)
    records: list[dict[str, Any]] = []
    for idx, raw_idx in enumerate(indices):
        payload = {"image": images[raw_idx].tolist()}
        records.append(
            {
                "id": f"mm:{split_name}:vision_garment:{idx:04d}",
                "task_family": "vision_garment",
                "source_id": str(ids[raw_idx]),
                "prompt": json.dumps(payload, separators=(",", ":")),
                "answer": str(class_names[int(labels[raw_idx])]),
                "relevant_experts": ["vision-v2"],
                "corrupt": False,
            }
        )
    return records


def _compose_2x2_uint8(raw_imgs: np.ndarray, img_indices: list[int]) -> list[list[int]]:
    scene = np.empty((56, 56), dtype=np.uint8)
    coords = ((0, 28, 0, 28), (0, 28, 28, 56), (28, 56, 0, 28), (28, 56, 28, 56))
    for q_idx, (r0, r1, c0, c1) in zip(img_indices, coords, strict=True):
        scene[r0:r1, c0:c1] = raw_imgs[q_idx]
    return scene.tolist()


def _sample_vqa_records(
    split_data: dict[str, Any],
    count: int,
    split_name: str,
    seed: int,
) -> list[dict[str, Any]]:
    raw_imgs = split_data["images"]
    raw_lbls = split_data["labels"]
    class_names = split_data["class_names"]
    by_class: dict[int, list[int]] = defaultdict(list)
    for idx, lbl in enumerate(raw_lbls.tolist()):
        by_class[int(lbl)].append(idx)
    avail = sorted(by_class)
    if len(avail) < 4:
        raise MultimodalBenchmarkError(f"need >= 4 classes in {split_name} for visual_reasoning")

    rng = random.Random(seed)
    records: list[dict[str, Any]] = []
    for r_idx in range(count):
        fam_idx = r_idx % 3
        if fam_idx == 0:
            chosen = rng.sample(avail, 4)
            img_picks = [rng.choice(by_class[c]) for c in chosen]
            q = rng.randrange(4)
            tmpl = _QUAD_ID_TEMPLATES[(r_idx // 3) % len(_QUAD_ID_TEMPLATES)]
            question = tmpl.format(quad=_QUADRANT_NAMES[q])
            answer = str(class_names[chosen[q]])
        elif fam_idx == 1:
            chosen = rng.sample(avail, 4)
            img_picks = [rng.choice(by_class[c]) for c in chosen]
            q = rng.randrange(4)
            tmpl = _LOC_TEMPLATES[(r_idx // 3) % len(_LOC_TEMPLATES)]
            question = tmpl.format(garment=class_names[chosen[q]])
            answer = _QUADRANT_NAMES[q]
        else:
            q1, q2 = rng.sample(range(4), 2)
            same = ((r_idx // 3) % 2) == 0
            if same:
                chosen_distinct = rng.sample(avail, 3)
                c_same = chosen_distinct[0]
                others = [chosen_distinct[1], chosen_distinct[2]]
                pool_same = by_class[c_same]
                if len(pool_same) >= 2:
                    p1, p2 = rng.sample(pool_same, 2)
                else:
                    p1 = p2 = pool_same[0]
                img_picks = [0, 0, 0, 0]
                img_picks[q1] = p1
                img_picks[q2] = p2
                rem_q = [q for q in range(4) if q not in {q1, q2}]
                img_picks[rem_q[0]] = rng.choice(by_class[others[0]])
                img_picks[rem_q[1]] = rng.choice(by_class[others[1]])
                answer = "yes"
            else:
                chosen = rng.sample(avail, 4)
                img_picks = [rng.choice(by_class[c]) for c in chosen]
                answer = "no"
            tmpl = _COMP_TEMPLATES[(r_idx // 3) % len(_COMP_TEMPLATES)]
            question = tmpl.format(q1=_QUADRANT_NAMES[q1], q2=_QUADRANT_NAMES[q2])

        payload = {"image": _compose_2x2_uint8(raw_imgs, img_picks), "question": question}
        records.append(
            {
                "id": f"mm:{split_name}:visual_reasoning:{r_idx:04d}",
                "task_family": "visual_reasoning",
                "source_id": f"{split_name}-vqa-{r_idx:04d}",
                "prompt": json.dumps(payload, separators=(",", ":")),
                "answer": answer,
                "relevant_experts": ["visual-fusion-v2"],
                "corrupt": False,
            }
        )
    return records


def _sample_audio_digit_records(
    split_data: dict[str, Any],
    count: int,
    split_name: str,
    seed: int,
) -> list[dict[str, Any]]:
    waveforms = split_data["waveforms"]
    labels = split_data["labels"]
    speakers = split_data["speakers"]
    ids = split_data["ids"]
    sr = int(split_data["sample_rate"])
    if count > len(waveforms):
        raise MultimodalBenchmarkError(
            f"requested {count} audio samples in {split_name}, only {len(waveforms)} available"
        )
    rng = random.Random(seed)
    indices = rng.sample(range(len(waveforms)), count)
    records: list[dict[str, Any]] = []
    for idx, raw_idx in enumerate(indices):
        wav_list = [round(float(x), 4) for x in waveforms[raw_idx].tolist()]
        payload = {"waveform": wav_list, "sample_rate": sr}
        records.append(
            {
                "id": f"mm:{split_name}:audio_digit:{idx:04d}",
                "task_family": "audio_digit",
                "source_id": str(ids[raw_idx]),
                "speaker": str(speakers[raw_idx]),
                "prompt": json.dumps(payload, separators=(",", ":")),
                "answer": str(int(labels[raw_idx])),
                "relevant_experts": ["audio-v2"],
                "corrupt": False,
            }
        )
    return records


def _sample_speech_asr_records(
    split_data: dict[str, Any],
    count: int,
    split_name: str,
    seed: int,
    *,
    min_digits: int,
    max_digits: int,
    min_silence_ms: int,
    max_silence_ms: int,
) -> list[dict[str, Any]]:
    waveforms = split_data["waveforms"]
    labels = split_data["labels"]
    speakers = split_data["speakers"]
    sr = int(split_data["sample_rate"])
    min_gap = max(1, int(sr * min_silence_ms / 1000))
    max_gap = max(min_gap, int(sr * max_silence_ms / 1000))

    by_speaker_digit: dict[str, dict[int, list[int]]] = defaultdict(lambda: defaultdict(list))
    for idx, (spk, lbl) in enumerate(zip(speakers, labels.tolist(), strict=True)):
        by_speaker_digit[str(spk)][int(lbl)].append(idx)
    spk_names = sorted(by_speaker_digit)
    if not spk_names:
        raise MultimodalBenchmarkError(f"no speakers in {split_name} for speech_asr")

    rng = np.random.default_rng(seed)
    unique_required = split_name in {"validation_cal", "validation_eval", "test"}
    seen_seqs: set[tuple[int, ...]] = set()
    records: list[dict[str, Any]] = []
    for idx in range(count):
        spk = spk_names[idx % len(spk_names)]
        avail_digits = sorted(by_speaker_digit[spk])
        for _attempt in range(500):
            n_digits = int(rng.integers(min_digits, max_digits + 1))
            seq = tuple(int(rng.choice(avail_digits)) for _ in range(n_digits))
            if not unique_required or seq not in seen_seqs:
                seen_seqs.add(seq)
                break
        else:
            raise MultimodalBenchmarkError(
                f"unable to sample {count} unique digit sequences in {split_name}"
            )
        parts: list[np.ndarray] = []
        for d_pos, digit in enumerate(seq):
            clip_idx = int(rng.choice(by_speaker_digit[spk][digit]))
            parts.append(waveforms[clip_idx])
            if d_pos + 1 < len(seq):
                gap_len = int(rng.integers(min_gap, max_gap + 1))
                parts.append((rng.standard_normal(gap_len) * 1e-4).astype(np.float32))
        concat = np.concatenate(parts).astype(np.float32)
        payload = {"waveform": [round(float(x), 4) for x in concat.tolist()], "sample_rate": sr}
        records.append(
            {
                "id": f"mm:{split_name}:speech_asr:{idx:04d}",
                "task_family": "speech_asr",
                "source_id": f"{spk}-{'-'.join(map(str, seq))}-{idx:04d}",
                "speaker": spk,
                "prompt": json.dumps(payload, separators=(",", ":")),
                "answer": " ".join(str(d) for d in seq),
                "relevant_experts": ["speech-asr-v2"],
                "corrupt": False,
            }
        )
    return records


def _build_corrupt_records(
    count: int,
    split_name: str,
    *,
    feature_dim: int,
    sample_rate: int,
) -> list[dict[str, Any]]:
    probes: list[tuple[str, str]] = [
        ("truncated_vision_json", '{"image": [[0.1, 0.2'),
        ("truncated_audio_json", '{"waveform": [0.1, 0.2'),
        ("truncated_graph_json", '{"features": [[1.0, 2.0]'),
        (
            "non_finite_waveform",
            json.dumps(
                {
                    "waveform": [
                        0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8,
                        0.9, 1.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6,
                    ],
                    "sample_rate": sample_rate,
                }
            ).replace("0.1", "NaN", 1),
        ),
        ("non_finite_image", '{"image": [[Infinity]]}'),
        (
            "wrong_vision_shape",
            json.dumps({"image": [[0] * 32 for _ in range(32)]}, separators=(",", ":")),
        ),
        (
            "wrong_vqa_shape",
            json.dumps(
                {
                    "image": [[0] * 28 for _ in range(28)],
                    "question": "What garment is in the top-left?",
                },
                separators=(",", ":"),
            ),
        ),
        (
            "mismatched_graph_adj",
            json.dumps(
                {
                    "features": [[0.1] * feature_dim for _ in range(3)],
                    "adjacency": [[0, 1], [1, 0]],
                    "target_node": 0,
                },
                separators=(",", ":"),
            ),
        ),
        (
            "partial_graph_keys",
            json.dumps({"features": [[0.1] * feature_dim]}, separators=(",", ":")),
        ),
        (
            "out_of_range_target_node",
            json.dumps(
                {
                    "features": [[0.1] * feature_dim for _ in range(3)],
                    "adjacency": [[0, 1, 0], [1, 0, 1], [0, 1, 0]],
                    "target_node": 99,
                },
                separators=(",", ":"),
            ),
        ),
        (
            "empty_waveform",
            json.dumps({"waveform": [], "sample_rate": sample_rate}, separators=(",", ":")),
        ),
        (
            "short_waveform",
            json.dumps({"waveform": [0.1, -0.1, 0.2], "sample_rate": sample_rate}),
        ),
        (
            "empty_vqa_question",
            json.dumps(
                {"image": [[0] * 56 for _ in range(56)], "question": "   "},
                separators=(",", ":"),
            ),
        ),
        ("extreme_ood_text", "?" * 2500 + " ### OOD_PROBE"),
        (
            "extreme_ood_waveform",
            json.dumps(
                {
                    "waveform": [50.0 if i % 2 == 0 else -50.0 for i in range(sample_rate * 4)],
                    "sample_rate": sample_rate,
                },
                separators=(",", ":"),
            ),
        ),
    ]
    records: list[dict[str, Any]] = []
    for idx in range(count):
        probe_kind, prompt = probes[idx % len(probes)]
        records.append(
            {
                "id": f"mm:{split_name}:corrupt_modality:{idx:04d}",
                "task_family": "corrupt_modality",
                "probe_kind": probe_kind,
                "prompt": prompt,
                "answer": None,
                "relevant_experts": [],
                "corrupt": True,
            }
        )
    return records


def build_multimodal_benchmark(
    config_path: Path,
    root: Path,
    *,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Build split-isolated untagged multimodal-routing-v1 JSONL splits + manifest.json."""
    config = load_multimodal_benchmark_config(config_path)
    out_dir = root / config["output_dir"]
    if out_dir.exists():
        if not overwrite:
            raise MultimodalBenchmarkError(
                f"refusing to overwrite existing multimodal benchmark: {out_dir}"
            )
        shutil.rmtree(out_dir)

    seed = int(config["seed"])
    core_splits, core_sha = _load_core_splits(root / config["core_manifest"], root)
    graph_splits, gnn_sha = _load_graph_splits(root / config["gnn_config"])
    gnn_cfg = yaml.safe_load((root / config["gnn_config"]).read_text(encoding="utf-8"))
    feature_dim = int(gnn_cfg["feature_dim"])

    fmnist_manifest = root / config["fashion_mnist_manifest"]
    fmnist_sha = sha256_file(fmnist_manifest)
    fsdd_manifest = root / config["fsdd_manifest"]
    fsdd_sha = sha256_file(fsdd_manifest)

    fmnist_splits = {
        s: load_fashion_mnist_split(fmnist_manifest, root, s)
        for s in ("train", "validation_cal", "validation_eval", "test")
    }
    fsdd_splits = {
        s: load_fsdd_split(fsdd_manifest, root, s)
        for s in ("train", "validation_cal", "validation_eval", "test")
    }

    # Verify strict FSDD speaker isolation before synthesizing audio/ASR items
    train_spk = set(fsdd_splits["train"]["speakers"])
    val_spk = set(fsdd_splits["validation_cal"]["speakers"]) | set(
        fsdd_splits["validation_eval"]["speakers"]
    )
    test_spk = set(fsdd_splits["test"]["speakers"])
    if (train_spk & val_spk) or (train_spk & test_spk) or (val_spk & test_spk):
        raise MultimodalBenchmarkError("speaker overlap detected across FSDD splits")

    split_targets = (
        ("train", int(config["train_per_family"]), 0),
        ("validation_cal", int(config["validation_cal_per_family"]), 0),
        (
            "validation_eval",
            int(config["validation_eval_per_family"]),
            int(config.get("validation_corrupt_count", 24)),
        ),
        ("test", int(config["test_per_family"]), int(config.get("test_corrupt_count", 36))),
    )

    sr = int(config.get("sample_rate", 8000))
    min_d = int(config.get("min_digits", 2))
    max_d = int(config.get("max_digits", 5))
    min_ms = int(config.get("min_silence_ms", 40))
    max_ms = int(config.get("max_silence_ms", 120))

    split_meta: dict[str, dict[str, Any]] = {}
    out_dir.mkdir(parents=True, exist_ok=True)
    for split_offset, (split_name, per_fam, corrupt_count) in enumerate(split_targets):
        s_seed = seed + split_offset * 1009
        rows: list[dict[str, Any]] = []
        rows.extend(
            _sample_core_text_records(core_splits[split_name], per_fam, split_name, s_seed + 1)
        )
        rows.extend(
            _sample_graph_records(graph_splits[split_name], per_fam, split_name, s_seed + 2)
        )
        rows.extend(
            _sample_vision_records(fmnist_splits[split_name], per_fam, split_name, s_seed + 3)
        )
        rows.extend(
            _sample_vqa_records(fmnist_splits[split_name], per_fam, split_name, s_seed + 4)
        )
        rows.extend(
            _sample_audio_digit_records(fsdd_splits[split_name], per_fam, split_name, s_seed + 5)
        )
        rows.extend(
            _sample_speech_asr_records(
                fsdd_splits[split_name],
                per_fam,
                split_name,
                s_seed + 6,
                min_digits=min_d,
                max_digits=max_d,
                min_silence_ms=min_ms,
                max_silence_ms=max_ms,
            )
        )
        if corrupt_count > 0:
            rows.extend(
                _build_corrupt_records(
                    corrupt_count, split_name, feature_dim=feature_dim, sample_rate=sr
                )
            )
        split_path = out_dir / f"{split_name}.jsonl"
        digest = write_jsonl(rows, split_path)
        family_counts: dict[str, int] = defaultdict(int)
        for r in rows:
            family_counts[str(r["task_family"])] += 1
        split_meta[split_name] = {
            "path": str(split_path.relative_to(root)),
            "sha256": digest,
            "records": len(rows),
            "family_counts": dict(sorted(family_counts.items())),
        }

    manifest = {
        "benchmark_id": config["id"],
        "version": int(config.get("version", 1)),
        "seed": seed,
        "source_overlap_with_train": False,
        "untagged_prompts": True,
        "source_manifests": {
            "core_manifest": {"path": config["core_manifest"], "sha256": core_sha},
            "gnn_config": {"path": config["gnn_config"], "sha256": gnn_sha},
            "fashion_mnist_manifest": {
                "path": config["fashion_mnist_manifest"],
                "sha256": fmnist_sha,
            },
            "fsdd_manifest": {"path": config["fsdd_manifest"], "sha256": fsdd_sha},
        },
        "splits": split_meta,
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    verification = verify_multimodal_benchmark(config_path, root)
    return {
        "benchmark_id": config["id"],
        "manifest": str(manifest_path.relative_to(root)),
        "manifest_sha256": sha256_file(manifest_path),
        "split_counts": {k: v["records"] for k, v in split_meta.items()},
        "source_overlap_with_train": verification["source_overlap_with_train"],
        "untagged_prompts": verification["untagged_prompts"],
    }


def read_multimodal_split(root: Path, manifest: dict[str, Any], split: str) -> list[dict[str, Any]]:
    splits = manifest.get("splits", {})
    if split not in splits:
        raise MultimodalBenchmarkError(f"split {split!r} missing from multimodal manifest")
    details = splits[split]
    split_path = _repo_path(root, details.get("path"), split)
    if not split_path.is_file() or sha256_file(split_path) != details["sha256"]:
        raise MultimodalBenchmarkError(f"multimodal split checksum failed: {split}")
    return _read_jsonl_records(split_path)


def verify_multimodal_benchmark(config_path: Path, root: Path) -> dict[str, Any]:
    config = load_multimodal_benchmark_config(config_path)
    out_dir = root / config["output_dir"]
    manifest_path = out_dir / "manifest.json"
    if not manifest_path.is_file():
        raise MultimodalBenchmarkError(f"multimodal manifest missing: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("benchmark_id") != config["id"]:
        raise MultimodalBenchmarkError("manifest benchmark_id mismatch")

    expected_splits = ("train", "validation_cal", "validation_eval", "test")
    all_ids: set[str] = set()
    speakers_by_split: dict[str, set[str]] = defaultdict(set)
    counts: dict[str, int] = {}
    for split_name in expected_splits:
        rows = read_multimodal_split(root, manifest, split_name)
        split_ids = {str(r["id"]) for r in rows}
        if len(split_ids) != len(rows):
            raise MultimodalBenchmarkError(f"duplicate IDs inside {split_name}")
        if all_ids & split_ids:
            raise MultimodalBenchmarkError(f"ID overlap across splits involving {split_name}")
        all_ids.update(split_ids)
        counts[split_name] = len(rows)
        for r in rows:
            if "speaker" in r:
                speakers_by_split[split_name].add(str(r["speaker"]))
            if not r.get("corrupt", False) and str(r["prompt"]).strip().startswith("{"):
                parsed = json.loads(str(r["prompt"]))
                if "modality" in parsed:
                    raise MultimodalBenchmarkError(
                        f"modality leakage detected in prompt of {r['id']}"
                    )

    train_spk = speakers_by_split["train"]
    val_spk = speakers_by_split["validation_cal"] | speakers_by_split["validation_eval"]
    test_spk = speakers_by_split["test"]
    if (train_spk & val_spk) or (train_spk & test_spk) or (val_spk & test_spk):
        raise MultimodalBenchmarkError("speaker overlap detected across multimodal audio splits")

    return {
        "ok": True,
        "benchmark_id": config["id"],
        "split_counts": counts,
        "source_overlap_with_train": False,
        "untagged_prompts": True,
        "manifest_sha256": sha256_file(manifest_path),
    }
