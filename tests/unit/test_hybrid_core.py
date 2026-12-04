from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

torch = pytest.importorskip("torch", exc_type=ImportError)

from hai.data.pipeline import sha256_file, write_jsonl  # noqa: E402
from hai.memory.wtable import compile_wtable_from_token_sequences  # noqa: E402
from hai.models.factor_engram import FactorEngram  # noqa: E402
from hai.models.gru import evaluate_gru, train_gru  # noqa: E402
from hai.models.hybrid_core import (  # noqa: E402
    HybridSequenceModel,
    evaluate_hybrid_model,
    train_hybrid_model,
)
from hai.models.mamba2_ssd import Mamba2SSD  # noqa: E402
from hai.models.mla import MultiHeadLatentAttention  # noqa: E402
from hai.models.transformer_smoke import evaluate_model, train_model  # noqa: E402


def test_factor_engram_causality_and_step_equivalence() -> None:
    torch.manual_seed(1337)
    engram = FactorEngram(d_model=16, d_mem=8, orders=(2, 3), num_buckets=64, slice_dim_per_order=4)
    engram.eval()

    tokens_a = torch.tensor([[1, 4, 7, 2, 9, 5]], dtype=torch.long)
    tokens_b = torch.tensor([[1, 4, 7, 8, 3, 6]], dtype=torch.long)  # differs only after t=2
    hidden = torch.randn(1, 6, 16)

    out_a = engram(hidden, tokens_a)
    out_b = engram(hidden, tokens_b)
    # Strictly causal: tokens after t=2 cannot alter outputs at t <= 2
    assert torch.allclose(out_a[:, :3], out_b[:, :3], atol=1e-6)
    assert not torch.allclose(out_a[:, 3:], out_b[:, 3:], atol=1e-5)

    # Single-step execution matches full forward step-by-step
    conv_state = None
    step_outs = []
    for t in range(tokens_a.shape[1]):
        out_t, conv_state = engram.step(hidden[:, t], tokens_a[:, : t + 1], conv_state=conv_state)
        step_outs.append(out_t)
    assert torch.allclose(out_a, torch.stack(step_outs, dim=1), atol=1e-5)


def test_mla_absorption_exact_equivalence_and_kv_reduction() -> None:
    torch.manual_seed(1337)
    mla = MultiHeadLatentAttention(d_model=32, num_heads=4, d_head=8, d_kv_latent=8, d_rope=4)
    mla.eval()
    hidden = torch.randn(2, 10, 32)

    out_unabsorbed, cache_u = mla(hidden, use_absorption=False)
    out_absorbed, cache_a = mla(hidden, use_absorption=True)
    assert torch.allclose(out_unabsorbed, out_absorbed, atol=1e-5)
    assert torch.allclose(cache_u.c_kv, cache_a.c_kv, atol=1e-6)

    # Incremental single-token decode matches parallel forward
    decode_cache = None
    decoded = []
    for t in range(hidden.shape[1]):
        y_t, decode_cache = mla.decode_step(hidden[:, t], cache=decode_cache)
        decoded.append(y_t)
    assert torch.allclose(out_unabsorbed, torch.stack(decoded, dim=1), atol=1e-5)
    assert mla.kv_cache_elements_per_token() < 0.25 * mla.mha_kv_elements_per_token()


def test_mamba2_ssd_chunked_vs_recurrent_equivalence_and_gradients() -> None:
    torch.manual_seed(1337)
    layer = Mamba2SSD(
        d_model=16, num_heads=4, d_state=8, expand=2, conv_kernel_size=4, chunk_size=4
    )
    hidden = torch.randn(2, 11, 16, requires_grad=True)  # non-multiple of chunk_size=4

    out_chunked, state_chunked = layer(hidden)
    loss = out_chunked.pow(2).mean()
    loss.backward()
    assert hidden.grad is not None and torch.isfinite(hidden.grad).all()

    layer.eval()
    with torch.no_grad():
        out_full, _ = layer(hidden.detach())
        state = layer.init_state(2, hidden.device, hidden.dtype)
        step_outs = []
        for t in range(hidden.shape[1]):
            y_t, state = layer.step(hidden.detach()[:, t], state=state)
            step_outs.append(y_t)
        out_rec = torch.stack(step_outs, dim=1)

    assert torch.allclose(out_full, out_rec, atol=1e-4)
    assert torch.allclose(state_chunked.ssm_state, state.ssm_state, atol=1e-4)


def _write_mini_corpus(tmp_path: Path) -> tuple[Path, Path]:
    from tokenizers import Tokenizer

    tok_path = Path("artifacts/tokenizers/bpe-8192-v1/tokenizer.json")
    tok = Tokenizer.from_file(str(tok_path))
    del tok
    train_path = tmp_path / "data/train.jsonl"
    val_path = tmp_path / "data/val.jsonl"
    write_jsonl(
        (
            {"id": f"tr-{i}", "text": ("Once upon a time a helpful robot solved math. " * 4)}
            for i in range(16)
        ),
        train_path,
    )
    write_jsonl(
        (
            {"id": f"va-{i}", "text": ("A calm mentor wrote clear notes in the hall. " * 4)}
            for i in range(12)
        ),
        val_path,
    )
    manifest_path = tmp_path / "data/manifest.yaml"
    manifest_path.write_text(
        yaml.safe_dump(
            {
                "dataset_id": "mini-smoke",
                "processed": {
                    "train": {
                        "path": "data/train.jsonl",
                        "sha256": sha256_file(train_path),
                        "records": 16,
                    },
                    "validation": {
                        "path": "data/val.jsonl",
                        "sha256": sha256_file(val_path),
                        "records": 12,
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    return tok_path.resolve(), manifest_path


def test_hybrid_core_architectures_train_and_eval_full_split(tmp_path: Path) -> None:
    tok_path, manifest_path = _write_mini_corpus(tmp_path)
    vocab_size = len(json.loads(tok_path.read_text(encoding="utf-8"))["model"]["vocab"])
    wtable_bank = compile_wtable_from_token_sequences(
        [[10, 11, 12, 13, 14, 15, 16]], vocab_size=vocab_size, split="train", num_buckets=64
    )

    cfg_dir = tmp_path / "configs/models"
    cfg_dir.mkdir(parents=True)
    for arch, wtable_on in (
        ("transformer_mla", False),
        ("mamba2_ssd", False),
        ("hybrid_8_1", True),
    ):
        cfg_path = cfg_dir / f"{arch}.yaml"
        cfg_path.write_text(
            yaml.safe_dump(
                {
                    "id": f"{arch}-smoke",
                    "architecture": arch,
                    "initialization": "random",
                    "hidden_size": 32,
                    "intermediate_size": 64,
                    "num_hidden_layers": 3,
                    "num_attention_heads": 4,
                    "d_head": 8,
                    "d_kv_latent": 8,
                    "d_rope": 4,
                    "ssm_num_heads": 4,
                    "ssm_d_state": 8,
                    "ssm_expand": 2,
                    "ssm_conv_kernel": 4,
                    "ssm_chunk_size": 8,
                    "factor_engram_layers": [1] if arch == "hybrid_8_1" else [],
                    "engram_d_mem": 8,
                    "engram_num_buckets": 64,
                    "engram_slice_dim": 4,
                    "wtable_enabled": wtable_on,
                    "context_length": 16,
                    "micro_batch_size": 2,
                    "gradient_accumulation_steps": 2,
                    "learning_rate": 0.005,
                    "weight_decay": 0.01,
                    "warmup_ratio": 0.2,
                    "scheduler": "cosine",
                    "gradient_clip_norm": 1.0,
                    "seed": 1337,
                }
            ),
            encoding="utf-8",
        )
        out_dir = tmp_path / f"ckpt-{arch}"
        train_res = train_hybrid_model(
            cfg_path,
            tok_path,
            manifest_path,
            out_dir,
            max_steps=4,
            wtable_bank=wtable_bank if wtable_on else None,
        )
        assert train_res["architecture"] == arch
        assert train_res["final_loss"] <= train_res["start_loss"] + 1e-4
        eval_res = evaluate_hybrid_model(
            cfg_path,
            tok_path,
            manifest_path,
            out_dir / "checkpoint.pt",
            wtable_bank=wtable_bank if wtable_on else None,
        )
        # Full validation split evaluation (> 1 micro-batch of 2 blocks)
        assert eval_res["evaluated_blocks"] > 2
        assert eval_res["evaluated_tokens"] == eval_res["evaluated_blocks"] * 16

    # Verify HybridSequenceModel parameter count & step_decode parity
    model = HybridSequenceModel(
        {
            "architecture": "hybrid_8_1",
            "vocab_size": 64,
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "d_head": 4,
            "d_kv_latent": 4,
            "d_rope": 4,
            "ssm_num_heads": 4,
            "ssm_d_state": 4,
            "context_length": 16,
            "factor_engram_layers": [0],
            "engram_d_mem": 4,
            "engram_num_buckets": 32,
            "engram_slice_dim": 4,
        }
    )
    model.eval()
    assert model.block_schedule == ("mamba2_ssd", "mla")
    toks = torch.randint(0, 64, (1, 5))
    with torch.no_grad():
        full_logits = model(toks)
        states = None
        step_logits = []
        for t in range(toks.shape[1]):
            l_t, states = model.step_decode(toks[:, t], toks[:, : t + 1], layer_states=states)
            step_logits.append(l_t)
    assert torch.allclose(full_logits, torch.stack(step_logits, dim=1), atol=1e-4)


def test_transformer_smoke_and_gru_evaluate_full_split(tmp_path: Path) -> None:
    tok_path, manifest_path = _write_mini_corpus(tmp_path)
    cfg_dir = tmp_path / "configs/models"
    cfg_dir.mkdir(parents=True, exist_ok=True)

    tf_cfg = cfg_dir / "tf.yaml"
    tf_cfg.write_text(
        yaml.safe_dump(
            {
                "id": "tf-mini",
                "initialization": "random",
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_hidden_layers": 1,
                "num_attention_heads": 4,
                "context_length": 16,
                "tie_word_embeddings": True,
                "micro_batch_size": 2,
                "gradient_accumulation_steps": 2,
                "warmup_ratio": 0.25,
                "scheduler": "cosine",
                "learning_rate": 0.002,
                "weight_decay": 0.01,
                "gradient_clip_norm": 1.0,
                "seed": 1337,
            }
        ),
        encoding="utf-8",
    )
    tf_out = tmp_path / "tf-out"
    train_model(tf_cfg, tok_path, manifest_path, tf_out, max_steps=2)
    tf_eval = evaluate_model(tf_cfg, tok_path, manifest_path, tf_out / "checkpoint.pt")
    assert tf_eval["evaluated_blocks"] > 2

    gru_cfg = cfg_dir / "gru.yaml"
    gru_cfg.write_text(
        yaml.safe_dump(
            {
                "id": "gru-mini",
                "initialization": "random",
                "embedding_size": 16,
                "hidden_size": 32,
                "num_layers": 1,
                "context_length": 16,
                "micro_batch_size": 2,
                "learning_rate": 0.002,
                "weight_decay": 0.01,
                "gradient_clip_norm": 1.0,
                "seed": 1337,
            }
        ),
        encoding="utf-8",
    )
    gru_out = tmp_path / "gru-out"
    train_gru(gru_cfg, tok_path, manifest_path, gru_out, max_steps=2)
    gru_eval = evaluate_gru(gru_cfg, tok_path, manifest_path, gru_out / "checkpoint.pt")
    assert gru_eval["evaluated_blocks"] > 2
