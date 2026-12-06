from __future__ import annotations

import hashlib
import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch import Tensor, nn

from hai.calibration.engine import (
    _fit_and_eval_methods,
    apply_calibrator_score,
    calibration_metrics,
    load_calibrator_artifact,
    save_calibrator_artifact,
)
from hai.common.checkpoints import save_checkpoint, verify_and_load_checkpoint
from hai.data.pipeline import sha256_file


class GNNEvaluationError(ValueError):
    """Raised when a GNN experiment violates its reproducibility contract."""


def load_gnn_config(path: Path) -> dict:
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or config.get("id") not in {"gnn-v1", "gnn-v2"}:
        raise GNNEvaluationError("GNN config must declare gnn-v1 or gnn-v2")
    if config.get("initialization") != "random":
        raise GNNEvaluationError("GNN must explicitly request random initialization")
    if config["id"] == "gnn-v1":
        required = (
            "seed", "nodes", "classes", "feature_dim", "hidden_dim", "training_steps",
            "learning_rate", "train_fraction", "validation_fraction",
        )
    else:
        if config.get("task_type") != "inductive_relational":
            raise GNNEvaluationError("gnn-v2 config must declare task_type: inductive_relational")
        required = (
            "seed", "seeds", "train_graphs", "validation_graphs", "test_graphs",
            "nodes_per_graph", "edge_probability", "feature_dim", "hidden_dim",
            "layers", "classes", "label_noise", "batch_size", "epochs",
            "learning_rate", "bootstrap_iterations", "output_dir",
        )
    missing = [key for key in required if key not in config]
    if missing:
        raise GNNEvaluationError(f"GNN config missing: {', '.join(missing)}")
    return config


def _seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _graph(config: dict) -> dict[str, Tensor | str]:
    """Build a deterministic homophilic graph and its fixed node splits."""
    generator = torch.Generator().manual_seed(config["seed"])
    nodes = config["nodes"]
    classes = config["classes"]
    labels = torch.arange(nodes, dtype=torch.long) % classes
    features = torch.randn(nodes, config["feature_dim"], generator=generator)
    random_values = torch.rand(nodes, nodes, generator=generator)
    adjacency = torch.zeros(nodes, nodes, dtype=torch.float32)
    for left in range(nodes):
        for right in range(left + 1, nodes):
            probability = (
                config["same_class_edge_probability"]
                if labels[left] == labels[right]
                else config["different_class_edge_probability"]
            )
            if random_values[left, right] < probability:
                adjacency[left, right] = 1.0
                adjacency[right, left] = 1.0
    degree = adjacency.sum(dim=1, keepdim=True)
    normalized = adjacency / degree.clamp_min(1.0)
    permutation = torch.randperm(nodes, generator=generator)
    train_count = int(nodes * config["train_fraction"])
    validation_count = int(nodes * config["validation_fraction"])
    train = permutation[:train_count]
    validation = permutation[train_count : train_count + validation_count]
    test = permutation[train_count + validation_count :]
    payload = {
        "labels": labels.tolist(),
        "features": features.tolist(),
        "adjacency": adjacency.tolist(),
        "train": train.tolist(),
        "validation": validation.tolist(),
        "test": test.tolist(),
    }
    graph_hash = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return {
        "features": features,
        "labels": labels,
        "adjacency": adjacency,
        "normalized_adjacency": normalized,
        "train": train,
        "validation": validation,
        "test": test,
        "graph_hash": graph_hash,
    }


class MessagePassingGNN(nn.Module):
    def __init__(self, feature_dim: int, hidden_dim: int, classes: int) -> None:
        super().__init__()
        self.self_projection = nn.Linear(feature_dim, hidden_dim)
        self.neighbor_projection = nn.Linear(feature_dim, hidden_dim)
        self.output = nn.Linear(hidden_dim, classes)

    def forward(self, features: Tensor, normalized_adjacency: Tensor) -> Tensor:
        hidden = torch.relu(
            self.self_projection(features)
            + self.neighbor_projection(normalized_adjacency @ features)
        )
        return self.output(hidden)


class FeatureOnlyMLP(nn.Module):
    def __init__(self, feature_dim: int, hidden_dim: int, classes: int) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, classes)
        )

    def forward(self, features: Tensor) -> Tensor:
        return self.network(features)


def _accuracy(logits: Tensor, labels: Tensor, indices: Tensor) -> float:
    if len(indices) == 0:
        return 0.0
    return float(logits[indices].argmax(dim=1).eq(labels[indices]).float().mean())


def _train_model(
    model: nn.Module,
    inputs: tuple[Tensor, ...],
    labels: Tensor,
    train: Tensor,
    config: dict,
) -> list[float]:
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"])
    losses = []
    model.train()
    for _ in range(config["training_steps"]):
        logits = model(*inputs)
        loss = nn.functional.cross_entropy(logits[train], labels[train])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    return losses


def _majority(labels: Tensor, indices: Tensor, classes: int) -> int:
    counts = torch.bincount(labels[indices], minlength=classes)
    return int(counts.argmax())


def graph_baseline(graph: dict, split: str, classes: int) -> float:
    indices = graph[split]
    train = set(int(value) for value in graph["train"])
    labels = graph["labels"]
    adjacency = graph["adjacency"]
    predictions = []
    fallback = _majority(labels, graph["train"], classes)
    for node in indices.tolist():
        neighbors = [
            neighbor
            for neighbor in adjacency[node].nonzero().flatten().tolist()
            if neighbor in train
        ]
        if not neighbors:
            predictions.append(fallback)
            continue
        predictions.append(_majority(labels, torch.tensor(neighbors), classes))
    return float(torch.tensor(predictions).eq(labels[indices]).float().mean())


def random_baseline(graph: dict, split: str, classes: int, seed: int) -> float:
    generator = torch.Generator().manual_seed(seed + 1)
    predictions = torch.randint(classes, (len(graph[split]),), generator=generator)
    return float(predictions.eq(graph["labels"][graph[split]]).float().mean())


def _fit_baseline_mlp(graph: dict, config: dict) -> tuple[float, list[float]]:
    _seed(config["seed"])
    model = FeatureOnlyMLP(config["feature_dim"], config["hidden_dim"], config["classes"])
    losses = _train_model(model, (graph["features"],), graph["labels"], graph["train"], config)
    model.eval()
    with torch.no_grad():
        accuracy = _accuracy(model(graph["features"]), graph["labels"], graph["validation"])
    return accuracy, losses


def train_gnn(config_path: Path, root: Path) -> dict:
    config = load_gnn_config(config_path)
    if config["id"] == "gnn-v2":
        return train_gnn_v2(config, root)
    _seed(config["seed"])
    graph = _graph(config)
    model = MessagePassingGNN(config["feature_dim"], config["hidden_dim"], config["classes"])
    losses = _train_model(
        model,
        (graph["features"], graph["normalized_adjacency"]),
        graph["labels"],
        graph["train"],
        config,
    )
    output = root / config["output_dir"]
    output.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output / "model.pt"
    save_checkpoint(
        {
            "config": config,
            "graph_hash": graph["graph_hash"],
            "state_dict": model.state_dict(),
            "losses": losses,
        },
        checkpoint_path,
    )
    metadata = {
        "gnn_id": config["id"],
        "initialization": config["initialization"],
        "seed": config["seed"],
        "graph_hash": graph["graph_hash"],
        "train_nodes": len(graph["train"]),
        "validation_nodes": len(graph["validation"]),
        "test_nodes": len(graph["test"]),
        "training_steps": config["training_steps"],
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "start_loss": losses[0],
        "final_loss": losses[-1],
        "checkpoint_sha256": sha256_file(checkpoint_path),
    }
    (output / "metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8"
    )
    return metadata


def _load(config_path: Path, root: Path) -> tuple[dict, dict, MessagePassingGNN]:
    config = load_gnn_config(config_path)
    checkpoint_path = root / config["output_dir"] / "model.pt"
    if not checkpoint_path.is_file():
        raise GNNEvaluationError(f"GNN checkpoint does not exist: {checkpoint_path}")
    checkpoint = verify_and_load_checkpoint(checkpoint_path, map_location="cpu")
    graph = _graph(config)
    if checkpoint["graph_hash"] != graph["graph_hash"]:
        raise GNNEvaluationError("GNN checkpoint graph hash does not match config")
    model = MessagePassingGNN(config["feature_dim"], config["hidden_dim"], config["classes"])
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return config, graph, model


def evaluate_gnn(config_path: Path, root: Path, split: str = "validation") -> dict:
    if split not in {"validation", "test"}:
        raise GNNEvaluationError("GNN evaluation split must be validation or test")
    config = load_gnn_config(config_path)
    if config["id"] == "gnn-v2":
        return evaluate_gnn_v2(config, root, split)
    config, graph, model = _load(config_path, root)
    with torch.no_grad():
        gnn_logits = model(graph["features"], graph["normalized_adjacency"])
    gnn_accuracy = _accuracy(gnn_logits, graph["labels"], graph[split])
    mlp_accuracy, _ = _fit_baseline_mlp(graph, config)
    graph_accuracy = graph_baseline(graph, split, config["classes"])
    random_accuracy = random_baseline(graph, split, config["classes"], config["seed"])
    best_baseline = max(mlp_accuracy, graph_accuracy, random_accuracy)
    return {
        "split": split,
        "graph_hash": graph["graph_hash"],
        "gnn_accuracy": gnn_accuracy,
        "mlp_accuracy": mlp_accuracy,
        "graph_baseline_accuracy": graph_accuracy,
        "random_baseline_accuracy": random_accuracy,
        "best_baseline_accuracy": best_baseline,
        "gnn_delta_vs_best_baseline": gnn_accuracy - best_baseline,
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "checkpoint_sha256": sha256_file(root / config["output_dir"] / "model.pt"),
    }


def compare_gnn(config_path: Path, root: Path, split: str = "validation") -> dict:
    config = load_gnn_config(config_path)
    if config["id"] == "gnn-v2":
        return compare_gnn_v2(config, root, split)
    result = evaluate_gnn(config_path, root, split)
    result["retained"] = result["gnn_delta_vs_best_baseline"] > 0.0
    result["conclusion"] = (
        "GNN adds validation accuracy beyond the strongest baseline."
        if result["retained"]
        else "GNN adds no measured validation accuracy beyond the strongest baseline."
    )
    return result


# ---------------------------------------------------------------------------
# Stage 3 Remediation (P18-v2): Inductive Multi-Graph Relational GNN
# ---------------------------------------------------------------------------


class _RelationalBlock(nn.Module):
    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.msg_net = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, hidden: Tensor, normalized_adjacency: Tensor) -> Tensor:
        agg = normalized_adjacency @ hidden
        msg = torch.cat((hidden, agg, hidden * agg), dim=-1)
        return hidden + self.msg_net(msg)


class RelationalGNN(nn.Module):
    """Residual multi-layer relational message-passing GNN (P18-v2)."""

    def __init__(self, feature_dim: int, hidden_dim: int, classes: int, layers: int = 3) -> None:
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.blocks = nn.ModuleList([_RelationalBlock(hidden_dim) for _ in range(layers)])
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, classes),
        )

    def forward(self, features: Tensor, normalized_adjacency: Tensor) -> Tensor:
        hidden = self.input_proj(features)
        for block in self.blocks:
            hidden = block(hidden, normalized_adjacency)
        return self.head(hidden)

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())


class TopologyOnlyGNN(nn.Module):
    """Attribute-blind GNN baseline receiving constant node features."""

    def __init__(self, feature_dim: int, hidden_dim: int, classes: int, layers: int = 3) -> None:
        super().__init__()
        self.gnn = RelationalGNN(feature_dim, hidden_dim, classes, layers=layers)

    def forward(self, features: Tensor, normalized_adjacency: Tensor) -> Tensor:
        return self.gnn(torch.ones_like(features), normalized_adjacency)

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())


class FeatureOnlyMLPV2(nn.Module):
    """Node-attribute-only residual MLP baseline ignoring graph edges."""

    def __init__(self, feature_dim: int, hidden_dim: int, classes: int) -> None:
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.block = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, classes),
        )

    def forward(self, features: Tensor) -> Tensor:
        hidden = self.input_proj(features)
        return self.head(hidden + self.block(hidden))

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())


def _inductive_relational_dataset(config: dict) -> dict[str, Any]:
    """Generate disjoint train/validation/test graphs with 1- and 2-hop attribute interactions."""
    feature_dim = int(config["feature_dim"])
    if feature_dim < 4:
        raise GNNEvaluationError("gnn-v2 feature_dim must be >= 4")
    min_nodes, max_nodes = (int(v) for v in config["nodes_per_graph"])
    edge_prob = float(config["edge_probability"])
    classes = int(config["classes"])
    label_noise = float(config["label_noise"])
    generator = torch.Generator().manual_seed(int(config["seed"]))

    splits: dict[str, list[dict[str, Any]]] = {}
    counts = {
        "train": int(config["train_graphs"]),
        "validation": int(config["validation_graphs"]),
        "test": int(config["test_graphs"]),
    }
    digest = hashlib.sha256()
    digest.update(
        json.dumps(
            {
                "id": config["id"],
                "seed": config["seed"],
                "counts": counts,
                "feature_dim": feature_dim,
                "classes": classes,
                "edge_probability": edge_prob,
                "label_noise": label_noise,
            },
            sort_keys=True,
        ).encode("utf-8")
    )

    q = feature_dim // 4
    for split_name, graph_count in counts.items():
        graphs: list[dict[str, Any]] = []
        for idx in range(graph_count):
            n = int(torch.randint(min_nodes, max_nodes + 1, (1,), generator=generator).item())
            features = torch.randn(n, feature_dim, generator=generator)
            rand_edges = torch.rand(n, n, generator=generator)
            upper = torch.triu(rand_edges < edge_prob, diagonal=1).float()
            adjacency = upper + upper.T
            for node in range(n):
                if float(adjacency[node].sum()) == 0.0:
                    nbr = (node + 1) % n
                    adjacency[node, nbr] = 1.0
                    adjacency[nbr, node] = 1.0
            norm_adj = adjacency / adjacency.sum(dim=1, keepdim=True).clamp_min(1.0)
            agg1 = norm_adj @ features
            agg2 = norm_adj @ agg1
            s1 = (
                (features[:, :q] * agg1[:, :q]).sum(dim=1)
                - (features[:, q : 2 * q] * agg1[:, q : 2 * q]).sum(dim=1)
                + 0.35 * features[:, :2].sum(dim=1)
            )
            s2 = (
                (features[:, 2 * q : 3 * q] * agg2[:, 2 * q : 3 * q]).sum(dim=1)
                - (features[:, 3 * q : 4 * q] * agg2[:, 3 * q : 4 * q]).sum(dim=1)
                + 0.35 * features[:, 2 * q : 2 * q + 2].sum(dim=1)
            )
            labels = (2 * (s2 > 0).long() + (s1 > 0).long()) % classes
            if label_noise > 0.0:
                flip_mask = torch.rand(n, generator=generator) < label_noise
                offsets = torch.randint(1, classes, (n,), generator=generator)
                labels = torch.where(flip_mask, (labels + offsets) % classes, labels)
            graphs.append(
                {
                    "graph_id": f"{split_name}-{idx:04d}",
                    "features": features,
                    "adjacency": adjacency,
                    "normalized_adjacency": norm_adj,
                    "labels": labels,
                }
            )
            digest.update(features.contiguous().numpy().tobytes())
            digest.update(adjacency.to(torch.uint8).contiguous().numpy().tobytes())
            digest.update(labels.to(torch.int64).contiguous().numpy().tobytes())
        splits[split_name] = graphs

    val_mid = max(1, len(splits["validation"]) // 2)
    splits["validation_cal"] = splits["validation"][:val_mid]
    splits["validation_eval"] = splits["validation"][val_mid:]
    return {
        **splits,
        "graph_hash": digest.hexdigest(),
    }


def _collate_graphs(
    graphs: list[dict[str, Any]], device: torch.device
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    batch_size = len(graphs)
    max_nodes = max(int(g["features"].shape[0]) for g in graphs)
    feat_dim = int(graphs[0]["features"].shape[1])
    feats = torch.zeros(batch_size, max_nodes, feat_dim, dtype=torch.float32)
    adjs = torch.zeros(batch_size, max_nodes, max_nodes, dtype=torch.float32)
    labels = torch.zeros(batch_size, max_nodes, dtype=torch.long)
    mask = torch.zeros(batch_size, max_nodes, dtype=torch.bool)
    for idx, graph in enumerate(graphs):
        n = int(graph["features"].shape[0])
        feats[idx, :n] = graph["features"]
        adjs[idx, :n, :n] = graph["normalized_adjacency"]
        labels[idx, :n] = graph["labels"]
        mask[idx, :n] = True
    return feats.to(device), adjs.to(device), labels.to(device), mask.to(device)


def _train_inductive_model(
    model: nn.Module,
    train_graphs: list[dict[str, Any]],
    config: dict,
    device: torch.device,
    *,
    uses_adjacency: bool,
    seed: int,
) -> list[float]:
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["learning_rate"]),
        weight_decay=float(config.get("weight_decay", 1e-4)),
    )
    epochs = int(config["epochs"])
    batch_size = min(int(config["batch_size"]), max(1, len(train_graphs)))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    rng = random.Random(seed)
    losses: list[float] = []
    model.train()
    for _ in range(epochs):
        order = list(range(len(train_graphs)))
        rng.shuffle(order)
        epoch_loss = 0.0
        batches = 0
        for start in range(0, len(order), batch_size):
            batch_graphs = [train_graphs[i] for i in order[start : start + batch_size]]
            feats, adjs, labels, mask = _collate_graphs(batch_graphs, device)
            logits = model(feats, adjs) if uses_adjacency else model(feats)
            loss = nn.functional.cross_entropy(logits[mask], labels[mask])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.detach().cpu())
            batches += 1
        scheduler.step()
        losses.append(epoch_loss / max(1, batches))
    return losses


def _eval_inductive_graphs(
    model: nn.Module,
    graphs: list[dict[str, Any]],
    device: torch.device,
    *,
    uses_adjacency: bool,
) -> tuple[float, list[float], list[float], list[int]]:
    model.eval()
    graph_accs: list[float] = []
    node_confs: list[float] = []
    node_correct: list[int] = []
    total_correct = 0
    total_nodes = 0
    with torch.no_grad():
        for start in range(0, len(graphs), 64):
            batch = graphs[start : start + 64]
            feats, adjs, labels, mask = _collate_graphs(batch, device)
            logits = model(feats, adjs) if uses_adjacency else model(feats)
            probs = torch.softmax(logits, dim=-1)
            confs, preds = probs.max(dim=-1)
            for idx, graph in enumerate(batch):
                n = int(graph["features"].shape[0])
                g_preds = preds[idx, :n]
                g_labels = labels[idx, :n]
                g_hits = g_preds.eq(g_labels)
                graph_accs.append(float(g_hits.float().mean().cpu()))
                total_correct += int(g_hits.sum().cpu())
                total_nodes += n
                node_confs.extend(confs[idx, :n].cpu().tolist())
                node_correct.extend(g_hits.to(torch.int64).cpu().tolist())
    return total_correct / max(1, total_nodes), graph_accs, node_confs, node_correct


def _bootstrap_ci(values: list[float], iterations: int, seed: int) -> list[float]:
    if not values:
        return [0.0, 0.0]
    arr = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    n = len(arr)
    samples = np.empty(iterations, dtype=np.float64)
    for idx in range(iterations):
        picks = rng.integers(0, n, size=n)
        samples[idx] = float(arr[picks].mean())
    low, high = np.percentile(samples, [2.5, 97.5])
    return [float(low), float(high)]


def train_gnn_v2(config: dict, root: Path) -> dict:
    data = _inductive_relational_dataset(config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seeds = [int(s) for s in config["seeds"]]
    layers = int(config["layers"])
    feature_dim = int(config["feature_dim"])
    hidden_dim = int(config["hidden_dim"])
    classes = int(config["classes"])

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()

    gnn_states: dict[str, dict[str, Any]] = {}
    mlp_states: dict[str, dict[str, Any]] = {}
    topo_states: dict[str, dict[str, Any]] = {}
    primary_losses: list[float] = []

    for idx, seed in enumerate(seeds):
        _seed(seed)
        gnn_model = RelationalGNN(feature_dim, hidden_dim, classes, layers=layers).to(device)
        losses = _train_inductive_model(
            gnn_model, data["train"], config, device, uses_adjacency=True, seed=seed
        )
        if idx == 0:
            primary_losses = losses
        gnn_states[str(seed)] = {k: v.detach().cpu() for k, v in gnn_model.state_dict().items()}

        _seed(seed)
        mlp_model = FeatureOnlyMLPV2(feature_dim, hidden_dim, classes).to(device)
        _train_inductive_model(
            mlp_model, data["train"], config, device, uses_adjacency=False, seed=seed
        )
        mlp_states[str(seed)] = {k: v.detach().cpu() for k, v in mlp_model.state_dict().items()}

        _seed(seed)
        topo_model = TopologyOnlyGNN(feature_dim, hidden_dim, classes, layers=layers).to(device)
        _train_inductive_model(
            topo_model, data["train"], config, device, uses_adjacency=True, seed=seed
        )
        topo_states[str(seed)] = {k: v.detach().cpu() for k, v in topo_model.state_dict().items()}

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
    peak_mem = int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0

    output = root / config["output_dir"]
    output.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output / "model.pt"
    primary_key = str(seeds[0])
    save_checkpoint(
        {
            "config": config,
            "graph_hash": data["graph_hash"],
            "state_dict": gnn_states[primary_key],
            "gnn_seed_states": gnn_states,
            "mlp_seed_states": mlp_states,
            "topology_seed_states": topo_states,
            "losses": primary_losses,
        },
        checkpoint_path,
    )

    # Fit held-out calibrator strictly on validation_cal and evaluate on disjoint validation_eval
    cal_model = RelationalGNN(feature_dim, hidden_dim, classes, layers=layers).to(device)
    cal_model.load_state_dict(gnn_states[primary_key])
    _, _, cal_scores, cal_labels = _eval_inductive_graphs(
        cal_model, data["validation_cal"], device, uses_adjacency=True
    )
    _, _, eval_scores, eval_labels = _eval_inductive_graphs(
        cal_model, data["validation_eval"], device, uses_adjacency=True
    )
    best_method, fitted_params, eval_method_metrics = _fit_and_eval_methods(
        cal_scores,
        cal_labels,
        eval_scores,
        eval_labels,
        ("temperature", "logistic", "isotonic"),
    )
    cal_artifact = {
        "schema_version": "3.0",
        "expert_id": "gnn-v2",
        "selected_method": best_method,
        "fitted_params": fitted_params[best_method],
        "all_fitted_params": fitted_params,
        "held_out_metrics": eval_method_metrics[best_method],
        "validation_cal_nodes": len(cal_labels),
        "validation_eval_nodes": len(eval_labels),
    }
    calibrator_path = output / "calibrator.json"
    cal_sha = save_calibrator_artifact(cal_artifact, calibrator_path)

    param_count = sum(p.numel() for p in cal_model.parameters())
    train_nodes = sum(int(g["features"].shape[0]) for g in data["train"])
    val_nodes = sum(int(g["features"].shape[0]) for g in data["validation"])
    test_nodes = sum(int(g["features"].shape[0]) for g in data["test"])
    val_result = evaluate_gnn_v2(config, root, "validation")
    metadata = {
        "gnn_id": config["id"],
        "task_type": config["task_type"],
        "initialization": config["initialization"],
        "device": str(device),
        "seeds": seeds,
        "graph_hash": data["graph_hash"],
        "train_graphs": len(data["train"]),
        "validation_graphs": len(data["validation"]),
        "test_graphs": len(data["test"]),
        "train_nodes": train_nodes,
        "validation_nodes": val_nodes,
        "test_nodes": test_nodes,
        "epochs": int(config["epochs"]),
        "parameter_count": param_count,
        "start_loss": primary_losses[0],
        "final_loss": primary_losses[-1],
        "elapsed_seconds": elapsed,
        "peak_memory_bytes": peak_mem,
        "validation_gnn_accuracy": val_result["gnn_accuracy"],
        "validation_mlp_accuracy": val_result["mlp_accuracy"],
        "validation_topology_accuracy": val_result["topology_baseline_accuracy"],
        "calibration_method": best_method,
        "validation_eval_ece": eval_method_metrics[best_method]["ece"],
        "validation_eval_brier": eval_method_metrics[best_method]["brier"],
        "calibrator_sha256": cal_sha,
        "checkpoint_sha256": sha256_file(checkpoint_path),
    }
    (output / "metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8"
    )
    return metadata


def evaluate_gnn_v2(config: dict, root: Path, split: str = "validation") -> dict:
    if split not in {"validation", "test"}:
        raise GNNEvaluationError("GNN evaluation split must be validation or test")
    checkpoint_path = root / config["output_dir"] / "model.pt"
    if not checkpoint_path.is_file():
        raise GNNEvaluationError(f"GNN checkpoint does not exist: {checkpoint_path}")
    checkpoint = verify_and_load_checkpoint(checkpoint_path, map_location="cpu")
    data = _inductive_relational_dataset(config)
    if checkpoint.get("graph_hash") != data["graph_hash"]:
        raise GNNEvaluationError("GNN checkpoint graph hash does not match config")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    feature_dim = int(config["feature_dim"])
    hidden_dim = int(config["hidden_dim"])
    classes = int(config["classes"])
    layers = int(config["layers"])
    seeds = [int(s) for s in config["seeds"]]
    eval_graphs = data[split]
    iters = int(config["bootstrap_iterations"])

    gnn_seed_accs: list[float] = []
    mlp_seed_accs: list[float] = []
    topo_seed_accs: list[float] = []
    gnn_graph_acc_matrix: list[list[float]] = []
    mlp_graph_acc_matrix: list[list[float]] = []
    topo_graph_acc_matrix: list[list[float]] = []

    for seed in seeds:
        skey = str(seed)
        gnn_model = RelationalGNN(feature_dim, hidden_dim, classes, layers=layers).to(device)
        gnn_model.load_state_dict(checkpoint["gnn_seed_states"][skey])
        acc, g_accs, _, _ = _eval_inductive_graphs(
            gnn_model, eval_graphs, device, uses_adjacency=True
        )
        gnn_seed_accs.append(acc)
        gnn_graph_acc_matrix.append(g_accs)

        mlp_model = FeatureOnlyMLPV2(feature_dim, hidden_dim, classes).to(device)
        mlp_model.load_state_dict(checkpoint["mlp_seed_states"][skey])
        m_acc, m_g_accs, _, _ = _eval_inductive_graphs(
            mlp_model, eval_graphs, device, uses_adjacency=False
        )
        mlp_seed_accs.append(m_acc)
        mlp_graph_acc_matrix.append(m_g_accs)

        topo_model = TopologyOnlyGNN(feature_dim, hidden_dim, classes, layers=layers).to(device)
        topo_model.load_state_dict(checkpoint["topology_seed_states"][skey])
        t_acc, t_g_accs, _, _ = _eval_inductive_graphs(
            topo_model, eval_graphs, device, uses_adjacency=True
        )
        topo_seed_accs.append(t_acc)
        topo_graph_acc_matrix.append(t_g_accs)

    gnn_per_graph = np.mean(np.asarray(gnn_graph_acc_matrix, dtype=np.float64), axis=0).tolist()
    mlp_per_graph = np.mean(np.asarray(mlp_graph_acc_matrix, dtype=np.float64), axis=0).tolist()
    topo_per_graph = np.mean(np.asarray(topo_graph_acc_matrix, dtype=np.float64), axis=0).tolist()

    # Empirical majority (computed from TRAIN labels only) and seeded random baseline on split
    train_labels = torch.cat([g["labels"] for g in data["train"]])
    majority_class = int(torch.bincount(train_labels, minlength=classes).argmax().item())
    seed_offset = 101 if split == "validation" else 202
    rand_gen = torch.Generator().manual_seed(int(config["seed"]) + seed_offset)
    maj_per_graph: list[float] = []
    rand_per_graph: list[float] = []
    total_nodes = 0
    maj_hits_total = 0
    rand_hits_total = 0
    for g in eval_graphs:
        lbl = g["labels"]
        n = int(lbl.shape[0])
        total_nodes += n
        m_hits = lbl.eq(majority_class)
        maj_hits_total += int(m_hits.sum())
        maj_per_graph.append(float(m_hits.float().mean()))
        r_preds = torch.randint(classes, (n,), generator=rand_gen)
        r_hits = r_preds.eq(lbl)
        rand_hits_total += int(r_hits.sum())
        rand_per_graph.append(float(r_hits.float().mean()))

    gnn_mean = float(np.mean(gnn_seed_accs))
    mlp_mean = float(np.mean(mlp_seed_accs))
    topo_mean = float(np.mean(topo_seed_accs))
    majority_acc = maj_hits_total / max(1, total_nodes)
    random_acc = rand_hits_total / max(1, total_nodes)

    gnn_ci = _bootstrap_ci(gnn_per_graph, iters, int(config["seed"]))
    mlp_ci = _bootstrap_ci(mlp_per_graph, iters, int(config["seed"]) + 1)
    topo_ci = _bootstrap_ci(topo_per_graph, iters, int(config["seed"]) + 2)
    maj_ci = _bootstrap_ci(maj_per_graph, iters, int(config["seed"]) + 3)
    rand_ci = _bootstrap_ci(rand_per_graph, iters, int(config["seed"]) + 4)

    baseline_entries = {
        "feature_mlp": (mlp_mean, mlp_ci),
        "topology_only": (topo_mean, topo_ci),
        "majority": (majority_acc, maj_ci),
        "random": (random_acc, rand_ci),
    }
    best_name = max(baseline_entries, key=lambda name: baseline_entries[name][0])
    best_baseline_acc, best_baseline_ci = baseline_entries[best_name]

    # Calibration evaluation (validation_eval for validation, full split for test)
    cal_target_graphs = data["validation_eval"] if split == "validation" else data["test"]
    primary_model = RelationalGNN(feature_dim, hidden_dim, classes, layers=layers).to(device)
    primary_model.load_state_dict(checkpoint["state_dict"])
    _, _, raw_confs, correct_flags = _eval_inductive_graphs(
        primary_model, cal_target_graphs, device, uses_adjacency=True
    )
    raw_cal_metrics = calibration_metrics(raw_confs, correct_flags)
    calibrator_path = root / config["output_dir"] / "calibrator.json"
    cal_metrics_out = dict(raw_cal_metrics)
    if calibrator_path.is_file():
        cal_artifact = load_calibrator_artifact(calibrator_path)
        cal_confs = [apply_calibrator_score(cal_artifact, c) for c in raw_confs]
        cal_metrics_out = calibration_metrics(cal_confs, correct_flags)

    return {
        "gnn_id": config["id"],
        "split": split,
        "graph_hash": data["graph_hash"],
        "graphs_evaluated": len(eval_graphs),
        "nodes_evaluated": total_nodes,
        "seeds": seeds,
        "gnn_accuracy": gnn_mean,
        "gnn_seed_accuracies": gnn_seed_accs,
        "gnn_95ci": gnn_ci,
        "mlp_accuracy": mlp_mean,
        "mlp_95ci": mlp_ci,
        "topology_baseline_accuracy": topo_mean,
        "topology_95ci": topo_ci,
        "majority_baseline_accuracy": majority_acc,
        "majority_95ci": maj_ci,
        "random_baseline_accuracy": random_acc,
        "random_95ci": rand_ci,
        "best_baseline_name": best_name,
        "best_baseline_accuracy": best_baseline_acc,
        "best_baseline_95ci": best_baseline_ci,
        "gnn_delta_vs_best_baseline": gnn_mean - best_baseline_acc,
        "non_overlapping_95ci": bool(gnn_ci[0] > best_baseline_ci[1]),
        "raw_ece": raw_cal_metrics["ece"],
        "raw_brier": raw_cal_metrics["brier"],
        "calibrated_ece": cal_metrics_out["ece"],
        "calibrated_brier": cal_metrics_out["brier"],
        "parameter_count": primary_model.parameter_count(),
        "checkpoint_sha256": sha256_file(checkpoint_path),
    }


def compare_gnn_v2(config: dict, root: Path, split: str = "validation") -> dict:
    result = evaluate_gnn_v2(config, root, split)
    retained = bool(result["gnn_delta_vs_best_baseline"] > 0.0 and result["non_overlapping_95ci"])
    result["retained"] = retained
    result["conclusion"] = (
        f"RelationalGNN beats {result['best_baseline_name']} on inductive {split} "
        "with non-overlapping 95% bootstrap CIs."
        if retained
        else (
            f"RelationalGNN did not beat {result['best_baseline_name']} "
            f"with non-overlapping 95% CIs on {split}."
        )
    )
    return result
