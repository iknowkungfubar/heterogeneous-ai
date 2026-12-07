from __future__ import annotations

import argparse
import json
from pathlib import Path

from hai.calibration.engine import (
    CalibrationError,
    calibrate,
    evaluate_consensus,
    write_report,
)
from hai.common.tracking import log_cli_run
from hai.data.pipeline import (
    DataGovernanceError,
    fetch_dataset,
    inspect_config,
    prepare_dataset,
    verify_dataset,
)
from hai.evaluation.ablation import AblationError, milestone_report, run_ablation
from hai.evaluation.benchmark import (
    BenchmarkError,
    evaluate_benchmark,
    evaluate_system,
    generate_benchmark,
    verify_benchmark,
)
from hai.experts.protocol import core_experts
from hai.graph.store import GraphError, GraphStore
from hai.graph.store import self_test as graph_self_test
from hai.memory.store import MemoryError, MemoryStore
from hai.memory.store import self_test as memory_self_test
from hai.memory.wtable import WTableGovernanceError, compile_wtable_from_manifest
from hai.retrieval.engine import (
    RetrievalError,
    build_index,
    evaluate_retrieval,
    train_encoder,
)
from hai.routing.router import (
    RouterError,
    build_router_dataset,
    evaluate_router,
    route_prompt,
    train_multimodal_router,
    train_router,
)
from hai.symbolic.reasoning import (
    SymbolicError,
    exact_arithmetic,
    solve_linear_equation_text,
)
from hai.tokenization.bpe import (
    TokenizerGovernanceError,
    inspect_tokenizer,
    train_tokenizer,
    verify_tokenizer,
)
from hai.verification.layer import self_test as verification_self_test


def env_check() -> int:
    try:
        import torch
    except ImportError as exc:
        print(json.dumps({"ok": False, "error": f"torch import failed: {exc}"}, indent=2))
        return 2

    result = {
        "ok": bool(torch.cuda.is_available()),
        "torch": torch.__version__,
        "hip": torch.version.hip,
        "gpu_available": bool(torch.cuda.is_available()),
        "device_count": int(torch.cuda.device_count()) if torch.cuda.is_available() else 0,
        "devices": [],
    }
    if torch.cuda.is_available():
        for idx in range(torch.cuda.device_count()):
            result["devices"].append({"index": idx, "name": torch.cuda.get_device_name(idx)})
    print(json.dumps(result, indent=2))
    return 0 if result["ok"] else 1


def _benchmark_config_path(value: str) -> Path:
    direct = Path(value)
    if direct.is_file():
        return direct
    aliases = {
        "core-objective-v1": Path("configs/benchmarks/core.yaml"),
        "core-objective-v2": Path("configs/benchmarks/core-v2.yaml"),
        "core-objective-v3": Path("configs/benchmarks/core-v3.yaml"),
    }
    try:
        return aliases[value]
    except KeyError as exc:
        raise OSError(f"unknown benchmark config: {value}") from exc


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="hai")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("env-check", help="show PyTorch/ROCm GPU visibility")
    data = sub.add_parser("data", help="inspect and verify governed dataset inputs")
    data_sub = data.add_subparsers(dest="data_command", required=True)
    inspect = data_sub.add_parser("inspect-config", help="validate a dataset config")
    inspect.add_argument("--config", type=Path, required=True)
    for command, help_text in (
        ("fetch", "acquire the allowlisted dataset into immutable raw JSONL"),
        ("prepare", "create deterministic processed splits"),
        ("verify", "verify manifest, checksums, and split disjointness"),
    ):
        action = data_sub.add_parser(command, help=help_text)
        action.add_argument("--config", type=Path, required=True)
    tokenizer = sub.add_parser("tokenizer", help="train and verify project-owned tokenizers")
    tokenizer_sub = tokenizer.add_subparsers(dest="tokenizer_command", required=True)
    train = tokenizer_sub.add_parser("train", help="train a BPE tokenizer from TRAIN only")
    train.add_argument("--config", type=Path, required=True)
    train.add_argument("--dataset-manifest", type=Path, required=True)
    inspect_tokenizer_parser = tokenizer_sub.add_parser("inspect", help="inspect encoded text")
    inspect_tokenizer_parser.add_argument("--tokenizer", type=Path, required=True)
    inspect_tokenizer_parser.add_argument("--text", required=True)
    verify_tokenizer_parser = tokenizer_sub.add_parser(
        "verify", help="verify tokenizer provenance and reload"
    )
    verify_tokenizer_parser.add_argument("--tokenizer", type=Path, required=True)
    model = sub.add_parser("model", help="create and inspect small research models")
    model_sub = model.add_subparsers(dest="model_command", required=True)
    create = model_sub.add_parser("create", help="report a randomly initialized model")
    create.add_argument("--config", type=Path, required=True)
    create.add_argument("--tokenizer", type=Path, required=True)
    train_model_parser = sub.add_parser("train", help="train the tiny causal decoder")
    train_model_parser.add_argument("--model", type=Path, required=True)
    train_model_parser.add_argument("--tokenizer", type=Path, required=True)
    train_model_parser.add_argument("--dataset-manifest", type=Path, required=True)
    train_model_parser.add_argument("--max-steps", type=int, required=True)
    train_model_parser.add_argument("--experiment", required=True)
    train_model_parser.add_argument("--resume", type=Path)
    sft_parser = sub.add_parser(
        "sft-adapt",
        help="adapt a project scratch checkpoint strictly on benchmark TRAIN JSON outputs",
    )
    sft_parser.add_argument("--model", type=Path, required=True)
    sft_parser.add_argument("--tokenizer", type=Path, required=True)
    sft_parser.add_argument("--checkpoint", type=Path, required=True)
    sft_parser.add_argument("--benchmark", type=Path, required=True)
    sft_parser.add_argument("--experiment", required=True)
    sft_parser.add_argument("--max-steps", type=int, default=150)
    sft_parser.add_argument("--learning-rate", type=float, default=1.5e-4)
    sft_parser.add_argument(
        "--target-schema",
        choices=("direct_answer", "formalizer"),
        default="direct_answer",
    )
    evaluate_parser = sub.add_parser("evaluate", help="evaluate a checkpoint on validation")
    evaluate_parser.add_argument("--model", type=Path, required=True)
    evaluate_parser.add_argument("--tokenizer", type=Path, required=True)
    evaluate_parser.add_argument("--dataset-manifest", type=Path, required=True)
    evaluate_parser.add_argument("--checkpoint", type=Path, required=True)
    generate_parser = sub.add_parser("generate", help="generate fixed greedy text")
    generate_parser.add_argument("--model", type=Path, required=True)
    generate_parser.add_argument("--tokenizer", type=Path, required=True)
    generate_parser.add_argument("--checkpoint", type=Path, required=True)
    generate_parser.add_argument("--prompt", required=True)
    compare_parser = sub.add_parser(
        "compare-errors", help="compare paired Transformer/GRU token errors"
    )
    compare_parser.add_argument("--transformer-model", type=Path, required=True)
    compare_parser.add_argument("--gru-model", type=Path, required=True)
    compare_parser.add_argument("--tokenizer", type=Path, required=True)
    compare_parser.add_argument("--dataset-manifest", type=Path, required=True)
    compare_parser.add_argument("--transformer-checkpoint", type=Path, required=True)
    compare_parser.add_argument("--gru-checkpoint", type=Path, required=True)
    compare_parser.add_argument("--max-blocks", type=int, default=128)
    symbolic = sub.add_parser("symbolic", help="run deterministic symbolic reasoning")
    symbolic_sub = symbolic.add_subparsers(dest="symbolic_command", required=True)
    solve = symbolic_sub.add_parser("solve", help="solve a safe arithmetic or linear equation")
    solve.add_argument("expression")
    symbolic_sub.add_parser("self-test", help="run deterministic symbolic self-tests")
    benchmark = sub.add_parser("benchmark", help="generate and score objective benchmarks")
    benchmark_sub = benchmark.add_subparsers(dest="benchmark_command", required=True)
    for command, help_text in (
        ("generate", "generate held-out benchmark partitions"),
        ("verify", "verify benchmark hashes and split isolation"),
    ):
        action = benchmark_sub.add_parser(command, help=help_text)
        action.add_argument("--config", type=Path, required=True)
    benchmark_evaluate = benchmark_sub.add_parser(
        "evaluate", help="evaluate one expert through the common harness"
    )
    benchmark_evaluate.add_argument("--config", type=Path, required=True)
    benchmark_evaluate_group = benchmark_evaluate.add_mutually_exclusive_group(required=True)
    benchmark_evaluate_group.add_argument("--expert")
    benchmark_evaluate_group.add_argument("--system", choices=("router-plus-verifier",))
    benchmark_evaluate.add_argument(
        "--split", choices=("train", "validation", "test"), default="validation"
    )
    expert = sub.add_parser("expert", help="run unified expert protocol checks")
    expert_sub = expert.add_subparsers(dest="expert_command", required=True)
    expert_self_test = expert_sub.add_parser("self-test", help="verify all core expert adapters")
    expert_self_test.add_argument("--all", action="store_true")
    verify = sub.add_parser("verify", help="run independent answer verification")
    verify_sub = verify.add_subparsers(dest="verify_command", required=True)
    verify_sub.add_parser("self-test", help="exercise verification and rejection paths")
    router = sub.add_parser("router", help="train and evaluate the task router")
    router_sub = router.add_subparsers(dest="router_command", required=True)
    router_dataset = router_sub.add_parser("build-dataset", help="build TRAIN-only router metadata")
    router_dataset.add_argument("--benchmark", required=True)
    router_mm_dataset = router_sub.add_parser(
        "build-multimodal-dataset",
        help="build split-isolated untagged multimodal-routing-v1 dataset",
    )
    router_mm_dataset.add_argument(
        "--config",
        type=Path,
        default=Path("configs/benchmarks/multimodal-routing-v1.yaml"),
    )
    router_mm_dataset.add_argument("--overwrite", action="store_true")
    router_train = router_sub.add_parser("train", help="train the interpretable router")
    router_train.add_argument("--mode", choices=("core", "multimodal"), default="core")
    router_train.add_argument("--config", type=Path, default=None)
    router_train.add_argument("--benchmark", default=None)
    router_train.add_argument("--split", choices=("train",), default="train")
    router_evaluate = router_sub.add_parser(
        "evaluate", help="evaluate router utility and expert cost"
    )
    router_evaluate.add_argument("--config", type=Path, required=True)
    router_evaluate.add_argument("--benchmark", required=True)
    router_evaluate.add_argument("--split", choices=("validation", "test"), default="validation")
    router_route = router_sub.add_parser("route", help="route one task with a decision trace")
    router_route.add_argument("--config", type=Path, required=True)
    router_route.add_argument("--category", required=True)
    router_route.add_argument("--prompt", required=True)
    system = sub.add_parser("system", help="evaluate unified multimodal orchestration suites")
    system_sub = system.add_subparsers(dest="system_command", required=True)
    system_eval = system_sub.add_parser(
        "evaluate", help="evaluate multimodal-routing validation or frozen TEST suite"
    )
    system_eval.add_argument(
        "--suite",
        choices=("multimodal-routing-validation", "multimodal-routing-test"),
        required=True,
    )
    system_eval.add_argument(
        "--config",
        type=Path,
        default=Path("configs/ablation/multimodal-routing-v1.yaml"),
    )
    calibrate_parser = sub.add_parser(
        "calibrate", help="fit validation-only confidence calibration"
    )
    calibrate_parser.add_argument(
        "--config", type=Path, default=Path("configs/benchmarks/core.yaml")
    )
    calibrate_parser.add_argument("--split", choices=("validation",), default="validation")
    calibrate_parser.add_argument(
        "--method", choices=("all", "temperature", "logistic", "isotonic"), default="all"
    )
    consensus = sub.add_parser("consensus", help="evaluate evidence-aware consensus")
    consensus_sub = consensus.add_subparsers(dest="consensus_command", required=True)
    consensus_evaluate = consensus_sub.add_parser(
        "evaluate", help="measure coverage and abstention"
    )
    consensus_evaluate.add_argument(
        "--config", type=Path, default=Path("configs/benchmarks/core.yaml")
    )
    consensus_evaluate.add_argument("--split", choices=("validation",), default="validation")
    evaluation = sub.add_parser("evaluation", help="produce calibration and reliability reports")
    evaluation_sub = evaluation.add_subparsers(dest="evaluation_command", required=True)
    reliability = evaluation_sub.add_parser(
        "reliability-report", help="write validation reliability metrics"
    )
    reliability.add_argument("--config", type=Path, default=Path("configs/benchmarks/core.yaml"))
    reliability.add_argument("--split", choices=("validation",), default="validation")
    ablation = sub.add_parser("ablation", help="run frozen milestone ablation suites")
    ablation_sub = ablation.add_subparsers(dest="ablation_command", required=True)
    ablation_run = ablation_sub.add_parser("run", help="evaluate a milestone suite")
    ablation_run.add_argument(
        "--suite", choices=("core-m2", "core-m2-v2", "core-m2-v3"), required=True
    )
    ablation_run.add_argument("--split", choices=("validation", "test"), default="test")
    wtable = sub.add_parser("wtable", help="compile TRAIN-only wtable-lm sparse tables")
    wtable_sub = wtable.add_subparsers(dest="wtable_command", required=True)
    wtable_compile = wtable_sub.add_parser("compile", help="compile tables from TRAIN split")
    wtable_compile.add_argument("--manifest", type=Path, required=True)
    wtable_compile.add_argument("--tokenizer", type=Path, required=True)
    wtable_compile.add_argument("--output", type=Path, required=True)
    wtable_compile.add_argument("--max-records", type=int, default=None)
    report = sub.add_parser("report", help="read milestone reports")
    report_sub = report.add_subparsers(dest="report_command", required=True)
    milestone = report_sub.add_parser("milestone", help="show an ablation milestone report")
    milestone.add_argument("name", choices=("M2", "M2-v2", "M2-v3"))
    retrieval = sub.add_parser("retrieval", help="train and evaluate semantic retrieval")
    retrieval_sub = retrieval.add_subparsers(dest="retrieval_command", required=True)
    retrieval_train = retrieval_sub.add_parser(
        "train-encoder", help="train a random-initialized dual encoder on TRAIN"
    )
    retrieval_train.add_argument(
        "--config", type=Path, default=Path("configs/models/embedding.yaml")
    )
    retrieval_index = retrieval_sub.add_parser("build-index", help="build the HNSW index")
    retrieval_index.add_argument(
        "--config", type=Path, default=Path("configs/models/embedding.yaml")
    )
    retrieval_index.add_argument("--split", choices=("validation",), default=None)
    retrieval_evaluate = retrieval_sub.add_parser(
        "evaluate", help="compare random, lexical, dense, and hybrid retrieval"
    )
    retrieval_evaluate.add_argument(
        "--config", type=Path, default=Path("configs/models/embedding.yaml")
    )
    retrieval_evaluate.add_argument("--split", choices=("validation",), default="validation")
    memory = sub.add_parser("memory", help="manage explicit memory stores")
    memory_sub = memory.add_subparsers(dest="memory_command", required=True)
    memory_init = memory_sub.add_parser("init", help="initialize the memory database")
    memory_init.add_argument("--db", type=Path, default=Path("artifacts/memory/memory.sqlite"))
    memory_sub.add_parser("self-test", help="exercise memory trust and retention controls")
    memory_inspect = memory_sub.add_parser("inspect", help="inspect non-deleted memory items")
    memory_inspect.add_argument(
        "--type", choices=("working", "episodic", "semantic", "procedural")
    )
    memory_inspect.add_argument("--db", type=Path, default=Path("artifacts/memory/memory.sqlite"))
    graph = sub.add_parser("graph", help="manage provenance-aware knowledge graphs")
    graph_sub = graph.add_subparsers(dest="graph_command", required=True)
    graph_init = graph_sub.add_parser("init", help="initialize the graph database")
    graph_init.add_argument("--db", type=Path, default=Path("artifacts/graphs/knowledge.sqlite"))
    graph_fixture = graph_sub.add_parser(
        "import-fixture", help="import deterministic JSONL graph records"
    )
    graph_fixture.add_argument("path", type=Path)
    graph_fixture.add_argument("--db", type=Path, default=Path("artifacts/graphs/knowledge.sqlite"))
    graph_query = graph_sub.add_parser("query", help="list trusted outgoing relations")
    graph_query.add_argument("--subject")
    graph_query.add_argument("--entity", dest="subject")
    graph_query.add_argument("--predicate")
    graph_query.add_argument("--relation", dest="predicate")
    graph_query.add_argument(
        "--min-trust", choices=("verified", "candidate", "untrusted"), default="verified"
    )
    graph_query.add_argument("--db", type=Path, default=Path("artifacts/graphs/knowledge.sqlite"))
    graph_path = graph_sub.add_parser("path", help="find a deterministic trusted path")
    graph_path.add_argument("--start", required=True)
    graph_path.add_argument("--goal", required=True)
    graph_path.add_argument("--max-hops", type=int, default=4)
    graph_path.add_argument(
        "--min-trust", choices=("verified", "candidate", "untrusted"), default="verified"
    )
    graph_path.add_argument("--db", type=Path, default=Path("artifacts/graphs/knowledge.sqlite"))
    graph_sub.add_parser("self-test", help="exercise graph provenance and trust controls")
    gnn = sub.add_parser("gnn", help="train and evaluate a scratch graph neural network")
    gnn_sub = gnn.add_subparsers(dest="gnn_command", required=True)
    gnn_train = gnn_sub.add_parser("train", help="train the GNN on graph TRAIN nodes")
    gnn_train.add_argument("--config", type=Path, default=Path("configs/models/gnn.yaml"))
    gnn_evaluate = gnn_sub.add_parser("evaluate", help="evaluate the GNN and baselines")
    gnn_evaluate.add_argument("--config", type=Path, default=Path("configs/models/gnn.yaml"))
    gnn_evaluate.add_argument("--split", choices=("validation", "test"), default="validation")
    compare = sub.add_parser(
        "compare", help="compare learned specialists with deterministic baselines"
    )
    compare_sub = compare.add_subparsers(dest="compare_command", required=True)
    graph_baseline = compare_sub.add_parser(
        "graph-baseline", help="compare graph baseline with a named model"
    )
    graph_baseline.add_argument("model", choices=("gnn-v1", "gnn-v2"))
    graph_baseline.add_argument("--config", type=Path, default=Path("configs/models/gnn.yaml"))
    graph_baseline.add_argument("--split", choices=("validation", "test"), default="validation")
    mamba = sub.add_parser("mamba", help="check and benchmark the state-space specialist")
    mamba_sub = mamba.add_subparsers(dest="mamba_command", required=True)
    compatibility = mamba_sub.add_parser(
        "compatibility-check", help="probe CPU/AMD GPU state-space compatibility"
    )
    compatibility.add_argument("--config", type=Path, default=Path("configs/models/ssm.yaml"))
    smoke = mamba_sub.add_parser("smoke-train", help="run a short scratch SSM training path")
    smoke.add_argument("--config", type=Path, default=Path("configs/models/ssm.yaml"))
    smoke.add_argument("--steps", type=int, default=100)
    benchmark_mamba = mamba_sub.add_parser("benchmark", help="compare SSM with a frozen GRU")
    benchmark_mamba.add_argument("--config", type=Path, default=Path("configs/models/ssm.yaml"))
    benchmark_mamba.add_argument("--against", required=True)
    benchmark_mamba.add_argument("--steps", type=int, default=100)
    vision = sub.add_parser("vision", help="train and evaluate a scratch vision specialist")
    vision_sub = vision.add_subparsers(dest="vision_command", required=True)
    vision_verify = vision_sub.add_parser(
        "data-verify", help="verify procedural image data provenance"
    )
    vision_verify.add_argument("--config", type=Path, default=Path("configs/models/vision.yaml"))
    vision_train = vision_sub.add_parser("train", help="train the vision specialist from scratch")
    vision_train.add_argument("--config", type=Path, default=Path("configs/models/vision.yaml"))
    vision_evaluate = vision_sub.add_parser("evaluate", help="evaluate vision on held-out images")
    vision_evaluate.add_argument("--config", type=Path, default=Path("configs/models/vision.yaml"))
    vision_evaluate.add_argument("--split", choices=("validation", "test"), default="validation")
    multimodal = sub.add_parser(
        "multimodal", help="align scratch image and text representations"
    )
    multimodal_sub = multimodal.add_subparsers(dest="multimodal_command", required=True)
    alignment_train = multimodal_sub.add_parser(
        "train-image-text-alignment", help="train paired image/text encoders"
    )
    alignment_train.add_argument(
        "--config", type=Path, default=Path("configs/models/multimodal.yaml")
    )
    alignment_data = multimodal_sub.add_parser(
        "data-verify", help="verify paired image/text provenance"
    )
    alignment_data.add_argument(
        "--config", type=Path, default=Path("configs/models/multimodal.yaml")
    )
    alignment_evaluate = multimodal_sub.add_parser(
        "evaluate-retrieval", help="evaluate bidirectional image/text retrieval"
    )
    alignment_evaluate.add_argument(
        "--config", type=Path, default=Path("configs/models/multimodal.yaml")
    )
    alignment_evaluate.add_argument(
        "--directions", default="image-to-text,text-to-image"
    )
    alignment_evaluate.add_argument("--split", choices=("validation", "test"), default="validation")
    fusion_train = multimodal_sub.add_parser(
        "train-fusion", help="train a visual reasoning fusion variant"
    )
    fusion_train.add_argument("--variant", choices=("projection", "cross-attention"), required=True)
    fusion_train.add_argument(
        "--config", type=Path, default=Path("configs/models/fusion.yaml")
    )
    fusion_data = multimodal_sub.add_parser(
        "fusion-data-verify", help="verify the visual reasoning task provenance"
    )
    fusion_data.add_argument(
        "--config", type=Path, default=Path("configs/models/fusion.yaml")
    )
    fusion_evaluate = multimodal_sub.add_parser(
        "evaluate", help="evaluate visual-objective fusion ablation"
    )
    fusion_evaluate.add_argument(
        "--suite",
        choices=("visual-objective-v1", "visual-objective-v2"),
        default="visual-objective-v1",
    )
    fusion_evaluate.add_argument(
        "--config", type=Path, default=Path("configs/models/fusion.yaml")
    )
    fusion_evaluate.add_argument("--split", choices=("validation", "test"), default="validation")
    audio = sub.add_parser("audio", help="train and evaluate a scratch audio specialist")
    audio_sub = audio.add_subparsers(dest="audio_command", required=True)
    audio_data = audio_sub.add_parser("data-verify", help="verify procedural waveform provenance")
    audio_data.add_argument("--config", type=Path, default=Path("configs/models/audio.yaml"))
    audio_train = audio_sub.add_parser("train", help="train the audio specialist from scratch")
    audio_train.add_argument("--config", type=Path, default=Path("configs/models/audio.yaml"))
    audio_train.add_argument(
        "--task", choices=("sound-classification",), default="sound-classification"
    )
    audio_evaluate = audio_sub.add_parser("evaluate", help="evaluate audio on held-out waveforms")
    audio_evaluate.add_argument("--config", type=Path, default=Path("configs/models/audio.yaml"))
    audio_evaluate.add_argument("--split", choices=("validation", "test"), default="validation")
    speech_data = audio_sub.add_parser(
        "speech-data-verify", help="verify source-safe paired audio/transcript data"
    )
    speech_data.add_argument("--config", type=Path, default=Path("configs/models/audio.yaml"))
    audio_alignment_train = audio_sub.add_parser(
        "train-alignment", help="train scratch audio-text alignment"
    )
    audio_alignment_train.add_argument(
        "--config", type=Path, default=Path("configs/models/audio.yaml")
    )
    audio_alignment_evaluate = audio_sub.add_parser(
        "evaluate-alignment", help="evaluate audio-text alignment"
    )
    audio_alignment_evaluate.add_argument(
        "--config", type=Path, default=Path("configs/models/audio.yaml")
    )
    audio_alignment_evaluate.add_argument(
        "--split", choices=("validation", "test"), default="validation"
    )
    audio_asr_train = audio_sub.add_parser("train-asr", help="train scratch audio recognition")
    audio_asr_train.add_argument("--config", type=Path, default=Path("configs/models/audio.yaml"))
    audio_asr_evaluate = audio_sub.add_parser("evaluate-asr", help="evaluate ASR WER")
    audio_asr_evaluate.add_argument(
        "--config", type=Path, default=Path("configs/models/audio.yaml")
    )
    audio_asr_evaluate.add_argument("--metric", choices=("wer",), default="wer")
    audio_asr_evaluate.add_argument(
        "--split", choices=("validation", "test"), default="validation"
    )
    world = sub.add_parser("world", help="generate GridWorld data, train, and evaluate rollouts")
    world_sub = world.add_subparsers(dest="world_command", required=True)
    world_gen = world_sub.add_parser(
        "generate-gridworld-data",
        help="generate layout-disjoint BFS-solvable gridworld-v1 dataset offline",
    )
    world_gen.add_argument(
        "--config", type=Path, default=Path("configs/models/world.yaml")
    )
    world_gen.add_argument("--overwrite", action="store_true")
    world_train = world_sub.add_parser(
        "train", help="train scratch transition or latent JEPA world model"
    )
    world_train.add_argument(
        "--config", type=Path, default=Path("configs/models/world.yaml")
    )
    world_eval = world_sub.add_parser(
        "evaluate-rollouts",
        help="evaluate world models and empirical baselines across rollout horizons",
    )
    world_eval.add_argument(
        "--config", type=Path, default=Path("configs/models/world.yaml")
    )
    world_eval.add_argument("--jepa-config", type=Path, default=None)
    world_eval.add_argument("--horizons", default="1,2,5,10")
    world_eval.add_argument(
        "--split", choices=("validation", "test"), default="validation"
    )
    world_eval.add_argument("--require-real-checkpoints", action="store_true")
    plan = sub.add_parser(
        "plan", help="evaluate exact search, world-model planning, and counterfactuals"
    )
    plan_sub = plan.add_subparsers(dest="plan_command", required=True)
    plan_eval = plan_sub.add_parser(
        "evaluate", help="evaluate exact and learned-world-model planners on GridWorld"
    )
    plan_eval.add_argument(
        "--planner",
        choices=("bfs", "astar", "random-walk", "world-model-search", "all"),
        required=True,
    )
    plan_eval.add_argument(
        "--environment", choices=("gridworld",), default="gridworld"
    )
    plan_eval.add_argument(
        "--split", choices=("validation", "test"), default="validation"
    )
    plan_eval.add_argument(
        "--config", type=Path, default=Path("configs/planning/gridworld-plan-v1.yaml")
    )
    plan_eval.add_argument("--model-dir", type=Path, default=None)
    plan_eval.add_argument("--jepa-dir", type=Path, default=None)
    plan_eval.add_argument("--beam-width", type=int, default=None)
    plan_eval.add_argument("--min-plan-confidence", type=float, default=None)
    plan_eval.add_argument("--include-counterfactual", action="store_true")
    plan_eval.add_argument("--require-real-checkpoints", action="store_true")
    plan_cf = plan_sub.add_parser(
        "counterfactual", help="evaluate counterfactual action and state-intervention reasoning"
    )
    plan_cf.add_argument(
        "--config", type=Path, default=Path("configs/planning/gridworld-plan-v1.yaml")
    )
    plan_cf.add_argument(
        "--split", choices=("validation", "test"), default="validation"
    )
    plan_cf.add_argument("--model-dir", type=Path, default=None)
    plan_cf.add_argument("--jepa-dir", type=Path, default=None)
    plan_cf.add_argument("--require-real-checkpoints", action="store_true")
    rl = sub.add_parser(
        "rl", help="train and evaluate compute-aware constrained RL orchestration"
    )
    rl_sub = rl.add_subparsers(dest="rl_command", required=True)
    rl_train = rl_sub.add_parser(
        "train-router", help="cache TRAIN outcomes, fit XGBoost baseline, and train rl-router-v1"
    )
    rl_train.add_argument(
        "--environment", choices=("orchestration-v1",), default="orchestration-v1"
    )
    rl_train.add_argument(
        "--config", type=Path, default=Path("configs/reinforcement/orchestration-v1.yaml")
    )
    rl_train.add_argument("--require-real-checkpoints", action="store_true")
    rl_eval = rl_sub.add_parser(
        "evaluate-router", help="evaluate rl-router-v1 against static, supervised, and all-experts"
    )
    rl_eval.add_argument("--against", default="static,xgboost,all-experts")
    rl_eval.add_argument(
        "--environment", choices=("orchestration-v1",), default="orchestration-v1"
    )
    rl_eval.add_argument("--split", choices=("validation", "test"), default="validation")
    rl_eval.add_argument(
        "--config", type=Path, default=Path("configs/reinforcement/orchestration-v1.yaml")
    )
    rl_eval.add_argument("--require-real-checkpoints", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "env-check":
        return env_check()
    if args.command == "memory":
        try:
            if args.memory_command == "init":
                store = MemoryStore(args.db)
                store.close()
                result = {"ok": True, "path": str(args.db)}
            elif args.memory_command == "self-test":
                result = memory_self_test()
            elif args.memory_command == "inspect":
                store = MemoryStore(args.db)
                try:
                    items = store.inspect(args.type)
                    result = {"items": items, "count": len(items)}
                finally:
                    store.close()
            else:
                return 2
            result["tracking"] = log_cli_run(
                f"memory-{args.memory_command}",
                result,
                tags={"phase": "P16", "command": f"memory-{args.memory_command}"},
            )
            print(json.dumps(result, indent=2, sort_keys=True))
        except (MemoryError, OSError, KeyError, json.JSONDecodeError) as exc:
            parser.error(str(exc))
        return 0
    if args.command == "graph":
        try:
            if args.graph_command == "init":
                store = GraphStore(args.db)
                store.close()
                result = {"ok": True, "path": str(args.db)}
            elif args.graph_command == "import-fixture":
                store = GraphStore(args.db)
                try:
                    result = store.import_fixture(args.path)
                finally:
                    store.close()
            elif args.graph_command == "query":
                if not args.subject:
                    parser.error("graph query requires --subject or --entity")
                store = GraphStore(args.db)
                try:
                    matches = store.find_entities(args.subject)
                    if not matches:
                        raise GraphError(f"entity label not found: {args.subject}")
                    relations = []
                    for entity in matches:
                        relations.extend(
                            store.neighbors(
                                entity["id"],
                                relation_type=args.predicate,
                                min_trust=args.min_trust,
                            )
                        )
                    result = {"entities": matches, "relations": relations, "count": len(relations)}
                finally:
                    store.close()
            elif args.graph_command == "path":
                store = GraphStore(args.db)
                try:
                    result = store.path(
                        args.start, args.goal, max_hops=args.max_hops, min_trust=args.min_trust
                    )
                finally:
                    store.close()
            elif args.graph_command == "self-test":
                result = graph_self_test()
            else:
                return 2
            result["tracking"] = log_cli_run(
                f"graph-{args.graph_command}",
                result,
                tags={"phase": "P17", "command": f"graph-{args.graph_command}"},
                params={"min_trust": getattr(args, "min_trust", "none")},
            )
            print(json.dumps(result, indent=2, sort_keys=True))
        except (GraphError, OSError, KeyError, json.JSONDecodeError) as exc:
            parser.error(str(exc))
        return 0
    if args.command == "gnn":
        from hai.models.gnn import GNNEvaluationError, evaluate_gnn, train_gnn

        try:
            if args.gnn_command == "train":
                result = train_gnn(args.config, Path.cwd())
            elif args.gnn_command == "evaluate":
                result = evaluate_gnn(args.config, Path.cwd(), args.split)
            else:
                return 2
            result["tracking"] = log_cli_run(
                f"gnn-{args.gnn_command}",
                result,
                tags={"phase": "P18", "command": f"gnn-{args.gnn_command}"},
                params={"split": getattr(args, "split", "none")},
            )
            print(json.dumps(result, indent=2, sort_keys=True))
        except (GNNEvaluationError, OSError, KeyError, json.JSONDecodeError) as exc:
            parser.error(str(exc))
        return 0
    if args.command == "compare":
        if args.compare_command != "graph-baseline":
            return 2
        from hai.models.gnn import GNNEvaluationError, compare_gnn

        try:
            if args.model not in {"gnn-v1", "gnn-v2"}:
                return 2
            result = compare_gnn(args.config, Path.cwd(), args.split)
            result["tracking"] = log_cli_run(
                f"compare-{args.model}",
                result,
                tags={"phase": "P18", "command": "compare-graph-baseline", "split": args.split},
                params={"model": args.model, "split": args.split},
            )
            print(json.dumps(result, indent=2, sort_keys=True))
        except (GNNEvaluationError, OSError, KeyError, json.JSONDecodeError) as exc:
            parser.error(str(exc))
        return 0
    if args.command == "mamba":
        from hai.models.state_space import (
            StateSpaceError,
            benchmark_against_gru,
            compatibility_check,
            smoke_train,
        )

        try:
            if args.mamba_command == "compatibility-check":
                result = compatibility_check(args.config, Path.cwd())
            elif args.mamba_command == "smoke-train":
                result = smoke_train(args.config, Path.cwd(), args.steps)
            elif args.mamba_command == "benchmark":
                result = benchmark_against_gru(
                    args.config, Path.cwd(), args.against, args.steps
                )
            else:
                return 2
            result["tracking"] = log_cli_run(
                f"mamba-{args.mamba_command}",
                result,
                tags={"phase": "P19", "command": f"mamba-{args.mamba_command}"},
                params={"steps": getattr(args, "steps", "none")},
            )
            print(json.dumps(result, indent=2, sort_keys=True))
        except (StateSpaceError, OSError, KeyError, json.JSONDecodeError) as exc:
            parser.error(str(exc))
        return 0
    if args.command == "vision":
        from hai.models.vision import VisionError, data_verify, evaluate_vision, train_vision

        try:
            if args.vision_command == "data-verify":
                result = data_verify(args.config, Path.cwd())
            elif args.vision_command == "train":
                result = train_vision(args.config, Path.cwd())
            elif args.vision_command == "evaluate":
                result = evaluate_vision(args.config, Path.cwd(), args.split)
            else:
                return 2
            result["tracking"] = log_cli_run(
                f"vision-{args.vision_command}",
                result,
                tags={"phase": "P20", "command": f"vision-{args.vision_command}"},
                params={"split": getattr(args, "split", "none")},
            )
            print(json.dumps(result, indent=2, sort_keys=True))
        except (VisionError, OSError, KeyError, json.JSONDecodeError) as exc:
            parser.error(str(exc))
        return 0
    if args.command == "multimodal":
        from hai.models.fusion import FusionError, evaluate_fusion, train_fusion
        from hai.models.fusion import data_verify as fusion_data_verify
        from hai.models.multimodal import MultimodalError, evaluate_alignment, train_alignment
        from hai.models.multimodal import data_verify as multimodal_data_verify

        try:
            if args.multimodal_command == "train-image-text-alignment":
                result = train_alignment(args.config, Path.cwd())
            elif args.multimodal_command == "data-verify":
                result = multimodal_data_verify(args.config, Path.cwd())
            elif args.multimodal_command == "evaluate-retrieval":
                result = evaluate_alignment(args.config, Path.cwd(), args.directions, args.split)
            elif args.multimodal_command == "train-fusion":
                result = train_fusion(args.config, Path.cwd(), args.variant)
            elif args.multimodal_command == "fusion-data-verify":
                result = fusion_data_verify(args.config, Path.cwd())
            elif args.multimodal_command == "evaluate":
                result = evaluate_fusion(args.config, Path.cwd(), args.suite, args.split)
            else:
                return 2
            mm_phase = (
                "P22"
                if args.multimodal_command in {"train-fusion", "fusion-data-verify", "evaluate"}
                else "P21"
            )
            result["tracking"] = log_cli_run(
                f"multimodal-{args.multimodal_command}",
                result,
                tags={"phase": mm_phase, "command": f"multimodal-{args.multimodal_command}"},
                params={
                    "directions": getattr(args, "directions", "none"),
                    "variant": getattr(args, "variant", "none"),
                    "split": getattr(args, "split", "none"),
                },
            )
            print(json.dumps(result, indent=2, sort_keys=True))
        except (MultimodalError, FusionError, OSError, KeyError, json.JSONDecodeError) as exc:
            parser.error(str(exc))
        return 0
    if args.command == "audio":
        from hai.models.audio import AudioError, evaluate_audio, train_audio
        from hai.models.audio import data_verify as audio_data_verify
        from hai.models.speech import SpeechError, evaluate_asr, train_asr
        from hai.models.speech import data_verify as speech_data_verify
        from hai.models.speech import evaluate_alignment as evaluate_speech_alignment
        from hai.models.speech import train_alignment as train_speech_alignment

        try:
            if args.audio_command == "data-verify":
                result = audio_data_verify(args.config, Path.cwd())
            elif args.audio_command == "train":
                result = train_audio(args.config, Path.cwd())
            elif args.audio_command == "evaluate":
                result = evaluate_audio(args.config, Path.cwd(), args.split)
            elif args.audio_command == "speech-data-verify":
                result = speech_data_verify(args.config, Path.cwd())
            elif args.audio_command == "train-alignment":
                result = train_speech_alignment(args.config, Path.cwd())
            elif args.audio_command == "evaluate-alignment":
                result = evaluate_speech_alignment(args.config, Path.cwd(), args.split)
            elif args.audio_command == "train-asr":
                result = train_asr(args.config, Path.cwd())
            elif args.audio_command == "evaluate-asr":
                result = evaluate_asr(args.config, Path.cwd(), args.split)
            else:
                return 2
            aud_phase = (
                "P24"
                if args.audio_command
                in {
                    "speech-data-verify",
                    "train-alignment",
                    "evaluate-alignment",
                    "train-asr",
                    "evaluate-asr",
                }
                else "P23"
            )
            result["tracking"] = log_cli_run(
                f"audio-{args.audio_command}",
                result,
                tags={"phase": aud_phase, "command": f"audio-{args.audio_command}"},
                params={"split": getattr(args, "split", "none")},
            )
            print(json.dumps(result, indent=2, sort_keys=True))
        except (AudioError, SpeechError, OSError, KeyError, json.JSONDecodeError) as exc:
            parser.error(str(exc))
        return 0
    if args.command == "retrieval":
        try:
            if args.retrieval_command == "train-encoder":
                result = train_encoder(args.config, Path.cwd())
            elif args.retrieval_command == "build-index":
                result = build_index(args.config, Path.cwd(), args.split)
            elif args.retrieval_command == "evaluate":
                result = evaluate_retrieval(args.config, Path.cwd(), args.split)
            else:
                return 2
            result["tracking"] = log_cli_run(
                f"retrieval-{args.retrieval_command}",
                result,
                tags={"phase": "P15", "command": f"retrieval-{args.retrieval_command}"},
                params={"split": getattr(args, "split", "none")},
            )
            print(json.dumps(result, indent=2, sort_keys=True))
        except (RetrievalError, OSError, KeyError, json.JSONDecodeError) as exc:
            parser.error(str(exc))
        return 0
    if args.command == "ablation":
        if args.ablation_command != "run":
            return 2
        try:
            from hai.common.checkpoints import write_sha256_sidecar

            result = run_ablation(
                Path("configs/ablation") / f"{args.suite}.yaml", Path.cwd(), args.split
            )
            if args.suite == "core-m2-v3" and args.split == "validation":
                report_path = Path("artifacts/ablations/core-m2-v3-validation.json")
            else:
                report_path = Path("artifacts/ablations") / f"{args.suite}.json"
            written = write_report(result, report_path)
            report_sha = write_sha256_sidecar(report_path)
            print(
                json.dumps(
                    {
                        **written,
                        "report_sha256": report_sha,
                        "tracking": log_cli_run(
                            f"ablation-{args.suite}-{args.split}",
                            result,
                            tags={"phase": "P14", "command": "ablation", "split": args.split},
                            params={"suite": args.suite, "split": args.split},
                        ),
                    },
                    indent=2,
                    sort_keys=True,
                )
            )
        except (AblationError, OSError, KeyError, json.JSONDecodeError) as exc:
            parser.error(str(exc))
        return 0
    if args.command == "wtable":
        if args.wtable_command != "compile":
            return 2
        try:
            result = compile_wtable_from_manifest(
                args.manifest,
                args.tokenizer,
                args.output,
                max_records=args.max_records,
            )
            print(json.dumps(result, indent=2, sort_keys=True))
        except (WTableGovernanceError, OSError, KeyError, json.JSONDecodeError) as exc:
            parser.error(str(exc))
        return 0
    if args.command == "report":
        if args.report_command != "milestone":
            return 2
        try:
            report_file = (
                Path("artifacts/ablations/core-m2-v3.json")
                if args.name == "M2-v3"
                else (
                    Path("artifacts/ablations/core-m2-v2.json")
                    if args.name == "M2-v2"
                    else Path("artifacts/ablations/core-m2.json")
                )
            )
            result = milestone_report(report_file)
            print(json.dumps(result, indent=2, sort_keys=True))
        except (AblationError, OSError, KeyError, json.JSONDecodeError) as exc:
            parser.error(str(exc))
        return 0
    if args.command == "calibrate":
        try:
            result = calibrate(args.config, Path.cwd(), args.split, args.method)
            cal_report_name = (
                "calibration-v3.json"
                if "core-v3" in str(args.config)
                else (
                    "calibration-v2.json"
                    if "core-v2" in str(args.config)
                    else "calibration-v1.json"
                )
            )
            report_result = write_report(
                result, Path("artifacts/calibration") / cal_report_name
            )
            report_result["tracking"] = log_cli_run(
                f"calibrate-{args.split}",
                result,
                tags={"phase": "P13", "command": "calibrate", "split": args.split},
                params={"method": args.method, "split": args.split},
            )
            print(
                json.dumps(report_result, indent=2, sort_keys=True)
            )
        except (CalibrationError, OSError, KeyError, json.JSONDecodeError) as exc:
            parser.error(str(exc))
        return 0
    if args.command == "consensus":
        if args.consensus_command != "evaluate":
            return 2
        try:
            result = evaluate_consensus(args.config, Path.cwd(), args.split)
            report_result = write_report(result, Path("artifacts/calibration/consensus-v1.json"))
            report_result["tracking"] = log_cli_run(
                f"consensus-{args.split}",
                result,
                tags={"phase": "P13", "command": "consensus", "split": args.split},
                params={"split": args.split},
            )
            print(
                json.dumps(report_result, indent=2, sort_keys=True)
            )
        except (CalibrationError, OSError, KeyError, json.JSONDecodeError) as exc:
            parser.error(str(exc))
        return 0
    if args.command == "evaluation":
        if args.evaluation_command != "reliability-report":
            return 2
        try:
            result = calibrate(args.config, Path.cwd(), args.split, "all")
            report_result = write_report(result, Path("artifacts/calibration/reliability-v1.json"))
            report_result["tracking"] = log_cli_run(
                f"reliability-{args.split}",
                result,
                tags={"phase": "P13", "command": "reliability-report", "split": args.split},
                params={"split": args.split},
            )
            print(
                json.dumps(report_result, indent=2, sort_keys=True)
            )
        except (CalibrationError, OSError, KeyError, json.JSONDecodeError) as exc:
            parser.error(str(exc))
        return 0
    if args.command == "data":
        try:
            if args.data_command == "inspect-config":
                result = inspect_config(args.config)
            elif args.data_command == "fetch":
                result = fetch_dataset(args.config, Path.cwd())
            elif args.data_command == "prepare":
                result = prepare_dataset(args.config, Path.cwd())
            elif args.data_command == "verify":
                result = verify_dataset(args.config, Path.cwd())
            else:
                return 2
            print(json.dumps(result, indent=2, sort_keys=True))
        except (DataGovernanceError, OSError) as exc:
            parser.error(str(exc))
        return 0
    if args.command == "tokenizer":
        try:
            if args.tokenizer_command == "train":
                result = train_tokenizer(args.config, args.dataset_manifest, Path.cwd())
            elif args.tokenizer_command == "inspect":
                result = inspect_tokenizer(args.tokenizer, args.text)
            elif args.tokenizer_command == "verify":
                result = verify_tokenizer(args.tokenizer, Path.cwd())
            else:
                return 2
            print(json.dumps(result, indent=2, sort_keys=True))
        except (TokenizerGovernanceError, OSError) as exc:
            parser.error(str(exc))
        return 0
    if args.command == "symbolic":
        try:
            if args.symbolic_command == "solve":
                result = (
                    solve_linear_equation_text(args.expression)
                    if "=" in args.expression
                    else exact_arithmetic(args.expression)
                )
                print(json.dumps({"value": result.value, "trace": result.trace}, indent=2))
            elif args.symbolic_command == "self-test":
                cases = [
                    exact_arithmetic("1 + 2 * 3").value == "7",
                    solve_linear_equation_text("3*x + 4 = 19").value == "5",
                ]
                print(
                    json.dumps(
                        {"ok": all(cases), "cases_passed": sum(cases), "cases_total": len(cases)}
                    )
                )
            else:
                return 2
        except (SymbolicError, OSError) as exc:
            parser.error(str(exc))
        return 0
    if args.command == "benchmark":
        try:
            if args.benchmark_command == "generate":
                result = generate_benchmark(args.config, Path.cwd())
            elif args.benchmark_command == "verify":
                result = verify_benchmark(args.config, Path.cwd())
            elif args.benchmark_command == "evaluate":
                result = (
                    evaluate_system(args.config, Path.cwd(), args.system, args.split)
                    if args.system
                    else evaluate_benchmark(args.config, Path.cwd(), args.expert, args.split)
                )
            else:
                return 2
            result["tracking"] = log_cli_run(
                f"benchmark-{args.benchmark_command}",
                result,
                tags={"phase": "evaluation", "command": f"benchmark-{args.benchmark_command}"},
                params={"split": getattr(args, "split", "none")},
            )
            print(json.dumps(result, indent=2, sort_keys=True))
        except (BenchmarkError, OSError, KeyError, json.JSONDecodeError) as exc:
            parser.error(str(exc))
        return 0
    if args.command == "verify":
        if args.verify_command != "self-test":
            return 2
        result = verification_self_test()
        result["tracking"] = log_cli_run(
            "verification-self-test",
            result,
            tags={"phase": "P12", "command": "verify-self-test"},
        )
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0
    if args.command == "expert":
        if args.expert_command != "self-test":
            return 2
        results = []
        for expert_id, adapter in core_experts(root=Path.cwd()).items():
            result = adapter.answer(f"self-test:{expert_id}", "3*x + 4 = 19")
            results.append(
                {
                    "expert": expert_id,
                    "status": result.status,
                    "serialized": bool(result.to_dict()),
                    "model_version": result.model_version,
                    "has_evidence": bool(result.evidence),
                }
            )
        print(
            json.dumps(
                {
                    "ok": all(item["serialized"] and item["has_evidence"] for item in results),
                    "experts": results,
                },
                indent=2,
            )
        )
        return 0
    if args.command == "router":
        try:
            if args.router_command == "build-multimodal-dataset":
                from hai.evaluation.multimodal_benchmark import (
                    MultimodalBenchmarkError,
                    build_multimodal_benchmark,
                )

                try:
                    result = build_multimodal_benchmark(
                        args.config, Path.cwd(), overwrite=args.overwrite
                    )
                except MultimodalBenchmarkError as exc:
                    parser.error(str(exc))
                result["tracking"] = log_cli_run(
                    "router-build-multimodal-dataset",
                    result,
                    tags={"phase": "P25", "command": "router-build-multimodal-dataset"},
                )
                print(json.dumps(result, indent=2, sort_keys=True))
                return 0
            if args.router_command == "train" and args.mode == "multimodal":
                cfg = args.config or Path("configs/routing/router-v4.yaml")
                bench = Path(args.benchmark or "configs/benchmarks/multimodal-routing-v1.yaml")
                result = train_multimodal_router(cfg, bench, Path.cwd(), args.split)
                result["tracking"] = log_cli_run(
                    "router-train-multimodal",
                    result,
                    tags={"phase": "P25", "command": "router-train-multimodal"},
                    params={"split": args.split},
                )
                print(json.dumps(result, indent=2, sort_keys=True))
                return 0

            benchmark_config = (
                _benchmark_config_path(args.benchmark)
                if args.router_command != "route" and args.benchmark is not None
                else None
            )
            if args.router_command == "build-dataset":
                if benchmark_config is None:
                    parser.error("router build-dataset requires --benchmark")
                result = build_router_dataset(benchmark_config, Path.cwd())
            elif args.router_command == "train":
                if args.config is None or benchmark_config is None:
                    parser.error("router train --mode core requires --config and --benchmark")
                result = train_router(args.config, benchmark_config, Path.cwd(), args.split)
            elif args.router_command == "evaluate":
                if benchmark_config is None:
                    parser.error("router evaluate requires --benchmark")
                result = evaluate_router(args.config, benchmark_config, Path.cwd(), args.split)
            elif args.router_command == "route":
                result = route_prompt(args.config, args.prompt, args.category, Path.cwd())
            else:
                return 2
            result["tracking"] = log_cli_run(
                f"router-{args.router_command}",
                result,
                tags={"phase": "P11", "command": f"router-{args.router_command}"},
                params={"split": getattr(args, "split", "none")},
            )
            print(json.dumps(result, indent=2, sort_keys=True))
        except (RouterError, OSError, KeyError, json.JSONDecodeError) as exc:
            parser.error(str(exc))
        return 0
    if args.command == "system":
        if args.system_command != "evaluate":
            return 2
        from hai.common.checkpoints import write_sha256_sidecar
        from hai.evaluation.multimodal_system import (
            MultimodalSystemError,
            evaluate_multimodal_system,
        )

        try:
            result = evaluate_multimodal_system(args.config, Path.cwd(), suite=args.suite)
            report_path = Path("artifacts/ablations") / f"{args.suite}.json"
            written = write_report(result, report_path)
            report_sha = write_sha256_sidecar(report_path)
            print(
                json.dumps(
                    {
                        **written,
                        "report_sha256": report_sha,
                        "tracking": log_cli_run(
                            f"system-{args.suite}",
                            result,
                            tags={"phase": "P25", "command": "system-evaluate"},
                            params={"suite": args.suite},
                        ),
                    },
                    indent=2,
                    sort_keys=True,
                )
            )
        except (MultimodalSystemError, CalibrationError, RouterError, OSError, KeyError) as exc:
            parser.error(str(exc))
        return 0
    if args.command == "world":
        if args.world_command == "generate-gridworld-data":
            from hai.world.gridworld import WorldDataError, generate_gridworld_dataset

            try:
                result = generate_gridworld_dataset(
                    args.config, Path.cwd(), overwrite=args.overwrite
                )
                result["tracking"] = log_cli_run(
                    "world-generate-gridworld-data",
                    result,
                    tags={"phase": "P26", "command": "world-generate-gridworld-data"},
                    params={"config": str(args.config), "overwrite": bool(args.overwrite)},
                )
                print(json.dumps(result, indent=2, sort_keys=True))
            except (WorldDataError, OSError, KeyError, json.JSONDecodeError) as exc:
                parser.error(str(exc))
            return 0
        if args.world_command == "train":
            from hai.world.gridworld import WorldDataError
            from hai.world.model import WorldModelError, train_world_model

            try:
                result = train_world_model(args.config, Path.cwd())
                result["tracking"] = log_cli_run(
                    "world-train",
                    result,
                    tags={"phase": "P26", "command": "world-train"},
                    params={"config": str(args.config)},
                )
                print(json.dumps(result, indent=2, sort_keys=True))
            except (
                WorldDataError,
                WorldModelError,
                OSError,
                KeyError,
                json.JSONDecodeError,
            ) as exc:
                parser.error(str(exc))
            return 0
        if args.world_command == "evaluate-rollouts":
            from hai.world.gridworld import WorldDataError
            from hai.world.rollouts import RolloutEvalError, evaluate_world_rollouts

            try:
                horizons = tuple(
                    int(part.strip())
                    for part in str(args.horizons).split(",")
                    if part.strip()
                )
                result = evaluate_world_rollouts(
                    args.config,
                    Path.cwd(),
                    jepa_config_path=args.jepa_config,
                    horizons=horizons,
                    split=args.split,
                    require_real_checkpoints=args.require_real_checkpoints,
                )
                result["tracking"] = log_cli_run(
                    f"world-evaluate-rollouts-{args.split}",
                    result,
                    tags={
                        "phase": "P26",
                        "command": "world-evaluate-rollouts",
                        "split": args.split,
                    },
                    params={"split": args.split, "horizons": args.horizons},
                )
                print(json.dumps(result, indent=2, sort_keys=True))
            except (
                WorldDataError,
                RolloutEvalError,
                OSError,
                KeyError,
                ValueError,
                json.JSONDecodeError,
            ) as exc:
                parser.error(str(exc))
            return 0
        return 2
    if args.command == "plan":
        from hai.planning.evaluate import (
            PlanningError,
            evaluate_counterfactual,
            evaluate_planning,
        )

        try:
            if args.plan_command == "evaluate":
                result = evaluate_planning(
                    args.config,
                    Path.cwd(),
                    planner=args.planner,
                    environment=args.environment,
                    split=args.split,
                    model_dir=args.model_dir,
                    jepa_dir=args.jepa_dir,
                    require_real_checkpoints=args.require_real_checkpoints,
                    beam_width=args.beam_width,
                    min_plan_confidence=args.min_plan_confidence,
                    include_counterfactual=args.include_counterfactual,
                )
                result["tracking"] = log_cli_run(
                    f"plan-evaluate-{args.planner}-{args.split}",
                    result,
                    tags={"phase": "P27", "command": "plan-evaluate", "split": args.split},
                    params={"planner": args.planner, "split": args.split},
                )
            elif args.plan_command == "counterfactual":
                result = evaluate_counterfactual(
                    args.config,
                    Path.cwd(),
                    split=args.split,
                    model_dir=args.model_dir,
                    jepa_dir=args.jepa_dir,
                    require_real_checkpoints=args.require_real_checkpoints,
                )
                result["tracking"] = log_cli_run(
                    f"plan-counterfactual-{args.split}",
                    result,
                    tags={"phase": "P27", "command": "plan-counterfactual", "split": args.split},
                    params={"split": args.split},
                )
            else:
                return 2
            print(json.dumps(result, indent=2, sort_keys=True))
        except (PlanningError, OSError, KeyError, ValueError, json.JSONDecodeError) as exc:
            parser.error(str(exc))
        return 0
    if args.command == "rl":
        from hai.reinforcement.env import ReinforcementError

        try:
            if args.rl_command == "train-router":
                from hai.reinforcement.train import train_rl_orchestrator

                result = train_rl_orchestrator(
                    args.config,
                    Path.cwd(),
                    environment=args.environment,
                    require_real_checkpoints=args.require_real_checkpoints,
                )
                result["tracking"] = log_cli_run(
                    f"rl-train-{args.environment}",
                    result,
                    tags={"phase": "P28", "command": "rl-train-router"},
                    params={"environment": args.environment},
                )
            elif args.rl_command == "evaluate-router":
                from hai.reinforcement.evaluate import evaluate_rl_orchestration

                against_list = [
                    item.strip() for item in str(args.against).split(",") if item.strip()
                ]
                result = evaluate_rl_orchestration(
                    args.config,
                    Path.cwd(),
                    environment=args.environment,
                    split=args.split,
                    against=against_list,
                    require_real_checkpoints=args.require_real_checkpoints,
                )
                result["tracking"] = log_cli_run(
                    f"rl-evaluate-{args.split}",
                    result,
                    tags={"phase": "P28", "command": "rl-evaluate-router", "split": args.split},
                    params={"environment": args.environment, "split": args.split},
                )
            else:
                return 2
            print(json.dumps(result, indent=2, sort_keys=True))
        except (ReinforcementError, OSError, KeyError, ValueError, json.JSONDecodeError) as exc:
            parser.error(str(exc))
        return 0
    if args.command == "model":
        from hai.models.gru import GRULanguageModel
        from hai.models.hybrid_core import SUPPORTED_ARCHITECTURES, HybridSequenceModel
        from hai.models.transformer_smoke import (
            TinyCausalDecoder,
            TransformerGovernanceError,
            load_model_config,
        )

        try:
            config = load_model_config(args.config)
            tokenizer_config = json.loads(args.tokenizer.read_text(encoding="utf-8"))
            config["vocab_size"] = len(tokenizer_config["model"]["vocab"])
            arch = config.get("architecture")
            if arch in SUPPORTED_ARCHITECTURES:
                model_obj = HybridSequenceModel(config)
            elif arch == "gru_language_model":
                model_obj = GRULanguageModel(config)
            else:
                model_obj = TinyCausalDecoder(config)
            result = {
                "initialization": config["initialization"],
                "architecture": arch,
                "parameter_count": model_obj.parameter_count(),
            }
            print(json.dumps(result, indent=2, sort_keys=True))
        except (TransformerGovernanceError, OSError, KeyError, json.JSONDecodeError) as exc:
            parser.error(str(exc))
        return 0
    from hai.models.gru import GRUGovernanceError, compare_errors, evaluate_gru, train_gru
    from hai.models.hybrid_core import (
        SUPPORTED_ARCHITECTURES,
        HybridCoreError,
        evaluate_hybrid_model,
        generate_hybrid_text,
        sft_adapt_hybrid_model,
        train_hybrid_model,
    )
    from hai.models.transformer_smoke import (
        TransformerGovernanceError,
        evaluate_model,
        generate_text,
        load_model_config,
        train_model,
    )

    try:
        if args.command == "sft-adapt":
            result = sft_adapt_hybrid_model(
                args.model,
                args.tokenizer,
                args.checkpoint,
                args.benchmark,
                Path("artifacts/checkpoints") / args.experiment,
                max_steps=args.max_steps,
                learning_rate=args.learning_rate,
                target_schema=args.target_schema,
            )
        elif args.command == "train":
            arch = load_model_config(args.model).get("architecture")
            if arch in SUPPORTED_ARCHITECTURES:
                result = train_hybrid_model(
                    args.model,
                    args.tokenizer,
                    args.dataset_manifest,
                    Path("artifacts/checkpoints") / args.experiment,
                    args.max_steps,
                    args.resume,
                )
            elif arch == "gru_language_model":
                result = train_gru(
                    args.model,
                    args.tokenizer,
                    args.dataset_manifest,
                    Path("artifacts/checkpoints") / args.experiment,
                    args.max_steps,
                    args.resume,
                )
            else:
                result = train_model(
                    args.model,
                    args.tokenizer,
                    args.dataset_manifest,
                    Path("artifacts/checkpoints") / args.experiment,
                    args.max_steps,
                    args.resume,
                )
        elif args.command == "evaluate":
            arch = load_model_config(args.model).get("architecture")
            if arch in SUPPORTED_ARCHITECTURES:
                result = evaluate_hybrid_model(
                    args.model, args.tokenizer, args.dataset_manifest, args.checkpoint
                )
            elif arch == "gru_language_model":
                result = evaluate_gru(
                    args.model, args.tokenizer, args.dataset_manifest, args.checkpoint
                )
            else:
                result = evaluate_model(
                    args.model, args.tokenizer, args.dataset_manifest, args.checkpoint
                )
        elif args.command == "generate":
            arch = load_model_config(args.model).get("architecture")
            if arch in SUPPORTED_ARCHITECTURES:
                result = generate_hybrid_text(
                    args.model, args.tokenizer, args.checkpoint, args.prompt
                )
            else:
                result = generate_text(args.model, args.tokenizer, args.checkpoint, args.prompt)
        elif args.command == "compare-errors":
            result = compare_errors(
                args.transformer_model,
                args.gru_model,
                args.tokenizer,
                args.dataset_manifest,
                args.transformer_checkpoint,
                args.gru_checkpoint,
                args.max_blocks,
            )
        else:
            return 2
        print(json.dumps(result, indent=2, sort_keys=True))
    except (
        TransformerGovernanceError,
        GRUGovernanceError,
        HybridCoreError,
        OSError,
        KeyError,
        json.JSONDecodeError,
    ) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
