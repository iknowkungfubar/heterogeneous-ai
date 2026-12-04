from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from hai.calibration.engine import calibrate, load_calibrator_artifact
from hai.evaluation.ablation import run_ablation_v2
from hai.evaluation.benchmark import (
    _manifest_path,
    _read_records,
    generate_benchmark,
    verify_benchmark,
)
from hai.experts.protocol import SymbolicExpert, core_experts
from hai.routing.router import load_router_artifact, train_router
from hai.verification.layer import verify_inference_result


def _setup_v2_benchmark(tmp_path: Path, samples_per_cat: int = 8) -> tuple[Path, Path, Path, Path]:
    bench_cfg = tmp_path / "configs/benchmarks/core-v2.yaml"
    bench_cfg.parent.mkdir(parents=True, exist_ok=True)
    bench_cfg.write_text(
        yaml.safe_dump(
            {
                "id": "core-objective-v2",
                "version": 2,
                "split_seed": 2026,
                "samples_per_category": samples_per_cat,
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
    generate_benchmark(bench_cfg, tmp_path)

    router_cfg = tmp_path / "configs/routing/default.yaml"
    router_cfg.parent.mkdir(parents=True, exist_ok=True)
    router_cfg.write_text(
        yaml.safe_dump(
            {
                "id": "router-v2",
                "output_dir": "artifacts/routers/router-v2",
                "confidence_threshold": 0.45,
                "cost_weight": 0.15,
                "ood_z_threshold": 6.0,
            }
        ),
        encoding="utf-8",
    )

    ablation_cfg = tmp_path / "configs/ablation/core-m2-v2.yaml"
    ablation_cfg.parent.mkdir(parents=True, exist_ok=True)
    ablation_cfg.write_text(
        yaml.safe_dump(
            {
                "id": "core-m2-v2",
                "benchmark": "core-objective-v2",
                "benchmark_config": "configs/benchmarks/core-v2.yaml",
                "frozen_validation_threshold": 0.50,
                "bootstrap_seeds": [1337],
                "bootstrap_iterations": 50,
                "variants": [
                    "transformer-mla",
                    "mamba2-ssd",
                    "hybrid-8-1-wtable",
                    "symbolic-only",
                    "heterogeneous-core",
                    "all-experts",
                ],
            }
        ),
        encoding="utf-8",
    )
    manifest_path = _manifest_path(tmp_path, {"id": "core-objective-v2"})
    return bench_cfg, router_cfg, ablation_cfg, manifest_path


def test_symbolic_expert_handles_all_formal_categories_and_rejects_prose() -> None:
    sym = SymbolicExpert()
    assert sym.answer("t1", "3 + 4 * 2").answer == "11"
    assert sym.answer("t2", "3*x + 4 = 19").answer == "5"
    assert sym.answer("t3", "True and not False").answer is True
    assert sym.answer("t4", "2 <= x <= 4").answer == [2, 3, 4]
    assert sym.answer("t5", "edges: a->d,a->b,b->c; path a to c").answer == ["a", "b", "c"]
    assert sym.answer("t6", "3, 7, 11, 15, ?").answer == 19
    assert sym.answer("t7", "convert 3 km to m").answer == "3000"
    assert sym.answer("t8", "2026-04-10 + 5 days").answer == "2026-04-15"

    # Unstructured prose must return not_applicable (no guessing)
    prose = sym.answer("t9", "Maya bought 4 boxes with 5 items each. How many items?")
    assert prose.status == "not_applicable"


def test_verifier_blocks_ungrounded_word_problem_formalization() -> None:
    from hai.common.schema import ExpertResult

    cheating = ExpertResult(
        schema_version="1.0",
        task_id="wp-1",
        expert_id="neuro-symbolic",
        model_version="neuro-symbolic-v2",
        answer="2",
        metadata={"formal_op": "arithmetic", "formal_expr": "1 + 1"},
    )
    check = verify_inference_result(
        "An organizer bought 4 boxes with 7 items and gave 5 away. How many remain?",
        cheating,
    )
    assert check.status == "rejected"


def test_core_v2_end_to_end_neuro_symbolic_beats_baselines(tmp_path: Path) -> None:
    bench_cfg, router_cfg, ablation_cfg, manifest_path = _setup_v2_benchmark(
        tmp_path, samples_per_cat=8
    )
    verification = verify_benchmark(bench_cfg, tmp_path)
    assert verification["ok"] is True
    assert verification["version"] == 2
    assert verification["split_counts"] == {"train": 72, "validation": 72, "test": 72}

    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    train_records = _read_records(tmp_path, manifest, "train")
    experts = core_experts(train_records=train_records)

    train_router(router_cfg, bench_cfg, tmp_path, split="train", experts=experts)
    router_art = load_router_artifact(tmp_path / "artifacts/routers/router-v2")

    cal_report = calibrate(bench_cfg, tmp_path, split="validation", experts=experts)
    cal_art = load_calibrator_artifact(Path(cal_report["calibrator_artifact"]))

    report = run_ablation_v2(
        ablation_cfg,
        tmp_path,
        split="validation",
        experts=experts,
        router_artifact=router_art,
        calibrator_artifact=cal_art,
    )

    sym_only = report["results"]["symbolic-only"]
    wtable_only = report["results"]["hybrid-8-1-wtable"]
    het_core = report["results"]["heterogeneous-core"]
    all_exp = report["results"]["all-experts"]
    baselines = report["empirical_baselines"]

    # Symbolic-only succeeds on 6 formal categories (6/9 = 66.7%), failing on prose/word problems
    assert 0.6 <= sym_only["task_accuracy"] < 0.75
    # Genuine heterogeneous-core beats symbolic-only, wtable-lm alone, AND empirical baselines!
    assert het_core["task_accuracy"] > sym_only["task_accuracy"]
    assert het_core["task_accuracy"] > wtable_only["task_accuracy"]
    assert het_core["task_accuracy"] > baselines["majority_class_accuracy"]
    assert het_core["task_accuracy"] > baselines["random_guess_accuracy"]
    # Router uses strictly fewer specialist calls per request than calling all experts
    assert het_core["experts_per_request"] < all_exp["experts_per_request"]


def test_core_v2_with_live_scratch_neural_models_in_pool(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch", exc_type=ImportError)

    from hai.decoding.pda import load_or_build_bpe_assets
    from hai.models.hybrid_core import HybridSequenceModel

    bench_cfg, router_cfg, ablation_cfg, manifest_path = _setup_v2_benchmark(
        tmp_path, samples_per_cat=4
    )
    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    train_records = _read_records(tmp_path, manifest, "train")

    tok_path = Path("artifacts/tokenizers/bpe-8192-v1/tokenizer.json")
    tok, _, _ = load_or_build_bpe_assets(tok_path)
    vocab_size = tok.get_vocab_size()
    torch.manual_seed(1337)

    neural_models = {}
    for arch, eid in (
        ("transformer_mla", "transformer-mla"),
        ("mamba2_ssd", "mamba2-ssd"),
        ("hybrid_8_1", "hybrid-8-1"),
    ):
        model = HybridSequenceModel(
            {
                "architecture": arch,
                "vocab_size": vocab_size,
                "hidden_size": 16,
                "intermediate_size": 32,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "d_head": 4,
                "d_kv_latent": 4,
                "d_rope": 4,
                "ssm_num_heads": 4,
                "ssm_d_state": 4,
                "context_length": 64,
                "factor_engram_layers": [0] if arch == "hybrid_8_1" else [],
                "engram_d_mem": 4,
                "engram_num_buckets": 32,
                "engram_slice_dim": 4,
            }
        )
        neural_models[eid] = (model, tok)

    experts = core_experts(train_records=train_records, neural_models=neural_models)
    train_router(router_cfg, bench_cfg, tmp_path, split="train", experts=experts)
    router_art = load_router_artifact(tmp_path / "artifacts/routers/router-v2")
    cal_report = calibrate(bench_cfg, tmp_path, split="validation", experts=experts)
    cal_art = load_calibrator_artifact(Path(cal_report["calibrator_artifact"]))

    report = run_ablation_v2(
        ablation_cfg,
        tmp_path,
        split="validation",
        experts=experts,
        router_artifact=router_art,
        calibrator_artifact=cal_art,
    )
    # All 6 variants are scored — zero NotApplicableExpert stubs!
    for variant in (
        "transformer-mla",
        "mamba2-ssd",
        "hybrid-8-1-wtable",
        "symbolic-only",
        "heterogeneous-core",
        "all-experts",
    ):
        assert report["results"][variant]["status"] == "scored"
    assert report["results"]["heterogeneous-core"]["experts_per_request"] < 6.0


def test_core_v3_benchmark_shared_lexicon_and_no_formal_target_leakage(tmp_path: Path) -> None:
    cfg = tmp_path / "configs/benchmarks/core-v3.yaml"
    cfg.parent.mkdir(parents=True, exist_ok=True)
    cfg.write_text(
        yaml.safe_dump(
            {
                "id": "core-objective-v3",
                "version": 3,
                "split_seed": 2027,
                "samples_per_category": 8,
                "train_samples_per_category": 16,
                "validation_samples_per_category": 8,
                "test_samples_per_category": 8,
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
    manifest = generate_benchmark(cfg, tmp_path)
    verification = verify_benchmark(cfg, tmp_path)
    assert verification["ok"] is True
    assert verification["version"] == 3
    assert verification["split_counts"] == {"train": 144, "validation": 72, "test": 72}

    train_rows = _read_records(tmp_path, manifest, "train")
    val_rows = _read_records(tmp_path, manifest, "validation")
    test_rows = _read_records(tmp_path, manifest, "test")

    wp_train = [r for r in train_rows if r["category"] == "word_problems"]
    assert len(wp_train) == 16
    assert all("formal_target" in r for r in wp_train)
    assert {r["formal_target"]["op"] for r in wp_train} == {
        "arithmetic",
        "linear_equations",
        "unit_conversion",
        "date_arithmetic",
    }
    assert all("formal_target" not in r for r in val_rows + test_rows)

    # Shared sentiment lexicon keeps train/test overlap while remaining prompt-disjoint
    train_lang = [r for r in train_rows if r["category"] == "language_classification"]
    test_lang = [r for r in test_rows if r["category"] == "language_classification"]
    train_words = {w for r in train_lang for w in r["prompt"].lower().split()}
    test_words = {w for r in test_lang for w in r["prompt"].lower().split()}
    assert len(train_words & test_words) >= 8


def test_live_bpe_pda_decoder_budgets_and_no_char_playback() -> None:
    import numpy as np

    import hai.experts.protocol as proto
    from hai.decoding.pda import PDAConstrainedDecoder, load_or_build_bpe_assets

    assert not hasattr(proto, "_pda_decode_chosen_answer")
    tok_path = Path("artifacts/tokenizers/bpe-8192-v1/tokenizer.json")
    tok, pmap, _ = load_or_build_bpe_assets(tok_path)

    # Formalizer schema requires > 24 BPE tokens (e.g., ~36-42 tokens) and fits within max_tokens=64
    target_formal = json.dumps(
        {"op": "date_arithmetic", "formal_expr": "2026-05-14 + 12 days"}, ensure_ascii=False
    )
    target_ids = tok.encode(target_formal).ids
    assert len(target_ids) > 24

    decoder_formal = PDAConstrainedDecoder(pmap, schema="formalizer")

    def formal_score_fn(prefix: list[int]) -> np.ndarray:
        scores = np.full(pmap.vocab_size, -20.0, dtype=np.float64)
        step = len(prefix)
        if step < len(target_ids):
            scores[target_ids[step]] = 5.0
        elif pmap.eos_id is not None:
            scores[pmap.eos_id] = 5.0
        return scores

    res_f = decoder_formal.decode_from_score_fn(
        "f1", formal_score_fn, schema="formalizer", max_tokens=64
    )
    assert res_f["valid"] is True
    assert res_f["parsed"] == {"op": "date_arithmetic", "formal_expr": "2026-05-14 + 12 days"}

    # direct_answer live BPE candidate prefix filtering within max_tokens=36
    cands = [json.dumps({"answer": opt}, ensure_ascii=False) for opt in ("library", "greenhouse")]
    cand_seqs = [tok.encode(c).ids for c in cands]
    decoder_ans = PDAConstrainedDecoder(pmap, schema="direct_answer")

    def ans_score_fn(prefix: list[int]) -> np.ndarray:
        scores = np.full(pmap.vocab_size, -20.0, dtype=np.float64)
        step = len(prefix)
        if step < len(cand_seqs[1]):
            scores[cand_seqs[1][step]] = 5.0
        elif pmap.eos_id is not None:
            scores[pmap.eos_id] = 5.0
        return scores

    res_a = decoder_ans.decode_from_score_fn(
        "a1",
        ans_score_fn,
        schema="direct_answer",
        max_tokens=36,
        allowed_token_seqs=cand_seqs,
    )
    assert res_a["valid"] is True
    assert res_a["parsed"] == {"answer": "greenhouse"}


def test_wtable_in_context_story_scoring_and_question_guard(tmp_path: Path) -> None:
    from hai.experts.protocol import WTableLanguageExpert

    bench_cfg, _, _, manifest_path = _setup_v2_benchmark(tmp_path, samples_per_cat=4)
    del bench_cfg
    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    train_records = _read_records(tmp_path, manifest, "train")
    val_records = _read_records(tmp_path, manifest, "validation")

    expert = WTableLanguageExpert.fit_on_train_records(train_records)
    story_records = [r for r in val_records if r["category"] == "story_comprehension"]
    correct = sum(
        int(expert.answer(r["id"], r["prompt"]).answer == r["answer"]) for r in story_records
    )
    assert correct == len(story_records)
    sample_res = expert.answer(story_records[0]["id"], story_records[0]["prompt"])
    assert sample_res.metadata["mode"] == "wtable_in_context_channels"
    assert sample_res.metadata["pda_backend"] == "bpe-8192-v1"

    # Word-problem question must return not_applicable instead of sentiment classification
    wp = expert.answer("wp-q", "Maya bought 4 boxes with 5 items each. How many items?")
    assert wp.status == "not_applicable"


def test_sft_adapt_formalizer_and_require_real_checkpoints(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch", exc_type=ImportError)

    from hai.decoding.pda import load_or_build_bpe_assets
    from hai.experts.protocol import NeuroSymbolicFormalizerExpert
    from hai.models.hybrid_core import HybridSequenceModel, sft_adapt_hybrid_model

    bench_cfg, _, _, manifest_path = _setup_v2_benchmark(tmp_path, samples_per_cat=4)
    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    train_records = _read_records(tmp_path, manifest, "train")

    # require_real_checkpoints=True rejects fallback formalizer when checkpoints are absent
    with pytest.raises(ValueError, match="require_real_checkpoints"):
        core_experts(train_records=train_records, root=tmp_path, require_real_checkpoints=True)

    canonical_tok_path = Path("artifacts/tokenizers/bpe-8192-v1/tokenizer.json").resolve()
    tok, _, is_canonical = load_or_build_bpe_assets(canonical_tok_path)
    if is_canonical:
        tok_path = canonical_tok_path
    else:
        tok_path = tmp_path / "fallback_tokenizer.json"
        tok.save(str(tok_path))
    vocab_size = tok.get_vocab_size()
    cfg_dir = tmp_path / "configs/models"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    model_cfg = cfg_dir / "tiny_hybrid.yaml"
    cfg_dict = {
        "id": "tiny-hybrid",
        "architecture": "hybrid_8_1",
        "initialization": "random",
        "vocab_size": vocab_size,
        "hidden_size": 16,
        "intermediate_size": 32,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "d_head": 4,
        "d_kv_latent": 4,
        "d_rope": 4,
        "ssm_num_heads": 4,
        "ssm_d_state": 4,
        "context_length": 128,
        "factor_engram_layers": [0],
        "engram_d_mem": 4,
        "engram_num_buckets": 32,
        "engram_slice_dim": 4,
        "seed": 1337,
    }
    model_cfg.write_text(yaml.safe_dump(cfg_dict), encoding="utf-8")

    torch.manual_seed(1337)
    base_model = HybridSequenceModel(cfg_dict)
    base_ckpt = tmp_path / "base/checkpoint.pt"
    from hai.common.checkpoints import save_checkpoint

    save_checkpoint({"model": base_model.state_dict()}, base_ckpt)
    sft_out = tmp_path / "formalizer-sft"
    summary = sft_adapt_hybrid_model(
        model_cfg,
        tok_path,
        base_ckpt,
        bench_cfg,
        sft_out,
        max_steps=2,
        target_schema="formalizer",
    )
    assert summary["target_schema"] == "formalizer"
    assert summary["train_samples"] > 0

    formalizer = NeuroSymbolicFormalizerExpert.fit_on_train_records(
        train_records, model=base_model, tokenizer=tok
    )
    assert formalizer.model_version == "neuro-symbolic-v3"
    res = formalizer.answer(
        "wp-1",
        "Maya bought 4 boxes with 5 apples in each box and gave 2 apples away. How many remain?",
    )
    assert res.metadata.get("formalization_mode") == "neural_sft_bpe_pda"
    assert res.status in {"ok", "error", "abstain"}
