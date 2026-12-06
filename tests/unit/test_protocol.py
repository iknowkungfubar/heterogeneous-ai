import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from hai.experts.protocol import (
    AudioExpert,
    GraphNeuralExpert,
    SpeechASRExpert,
    VisionExpert,
    VisualReasoningExpert,
    _parse_modality_payload,
    all_experts,
    core_experts,
    stage3_experts,
)


def test_all_core_experts_emit_versioned_results_with_provenance() -> None:
    results = [
        adapter.answer(f"task-{expert_id}", "3*x + 4 = 19")
        for expert_id, adapter in core_experts().items()
    ]
    assert {result.schema_version for result in results} == {"1.0"}
    assert all(result.model_version for result in results)
    assert all(result.evidence for result in results)
    assert all(result.to_dict()["schema_version"] == "1.0" for result in results)


def test_stage3_experts_handle_missing_checkpoints_and_mismatched_inputs(tmp_path: Path) -> None:
    pool = stage3_experts(root=tmp_path, require_real_checkpoints=False)
    assert set(pool) == {
        "gnn-v2",
        "vision-v2",
        "visual-fusion-v2",
        "audio-v2",
        "speech-asr-v2",
    }
    for eid, adapter in pool.items():
        res = adapter.answer(f"plain-{eid}", "3*x + 4 = 19")
        assert res.status == "not_applicable"
        assert res.to_dict()["schema_version"] == "1.0"

        bad_json = adapter.answer(f"bad-{eid}", f'{{"modality": "{eid}", broken')
        assert bad_json.status in {"not_applicable", "error"}

    with pytest.raises(ValueError, match="missing Stage 3 checkpoints"):
        stage3_experts(root=tmp_path, require_real_checkpoints=True)


def test_stage3_experts_end_to_end_sha256_verified_inference(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch", exc_type=ImportError)

    from hai.calibration.engine import save_calibrator_artifact
    from hai.common.checkpoints import save_checkpoint
    from hai.models.audio import AudioConformerTiny, load_audio_config
    from hai.models.fusion import FusionModelV2, load_fusion_config
    from hai.models.gnn import RelationalGNN, load_gnn_config
    from hai.models.speech import CTCAudioASR
    from hai.models.vision import ConvStemViT, load_vision_config

    # 1. GNN-v2 synthetic checkpoint + calibrator
    gnn_cfg = load_gnn_config(Path("configs/models/gnn-v2.yaml"))
    gnn_cfg.update({"feature_dim": 8, "hidden_dim": 16, "layers": 2, "classes": 4})
    gnn_model = RelationalGNN(8, 16, 4, layers=2)
    gnn_ckpt = tmp_path / "artifacts/gnn/gnn-v2/model.pt"
    save_checkpoint({"config": gnn_cfg, "state_dict": gnn_model.state_dict()}, gnn_ckpt)
    save_calibrator_artifact(
        {"selected_method": "temperature", "fitted_params": {"temperature": 1.0}},
        tmp_path / "artifacts/gnn/gnn-v2/calibrator.json",
    )

    # 2. Vision-v2 synthetic checkpoint + calibrator
    vis_cfg = load_vision_config(Path("configs/models/vision-v2.yaml"))
    vis_cfg.update({"embedding_dim": 32, "feedforward_dim": 64, "layers": 1})
    vis_model = ConvStemViT(vis_cfg)
    vis_ckpt = tmp_path / "artifacts/vision/vision-v2/checkpoint.pt"
    save_checkpoint({"config": vis_cfg, "state_dict": vis_model.state_dict()}, vis_ckpt)
    save_calibrator_artifact(
        {"selected_method": "temperature", "fitted_params": {"temperature": 1.0}},
        tmp_path / "artifacts/vision/vision-v2/calibrator.json",
    )

    # 3. Visual-fusion-v2 synthetic checkpoint + calibrator
    fus_cfg = load_fusion_config(Path("configs/models/fusion-v2.yaml"))
    fus_cfg.update({"fusion_dim": 32, "hidden_dim": 48, "vision_layers": 1, "text_layers": 1})
    from hai.decoding.pda import build_fallback_bpe_assets

    fb_tok, _ = build_fallback_bpe_assets()
    v_size = int(fb_tok.get_vocab_size())
    pad_id = int(fb_tok.token_to_id("<pad>") or 0)
    fus_model = FusionModelV2(fus_cfg, v_size, "projection", pad_id=pad_id)
    fus_ckpt = tmp_path / "artifacts/multimodal/fusion-v2/projection/checkpoint.pt"
    save_checkpoint(
        {
            "config": fus_cfg,
            "variant": "projection",
            "vocab_size": v_size,
            "pad_id": pad_id,
            "state_dict": fus_model.state_dict(),
        },
        fus_ckpt,
    )
    (tmp_path / "artifacts/multimodal/fusion-v2/projection/metadata.json").write_text(
        json.dumps({"validation_accuracy": 0.8}), encoding="utf-8"
    )
    save_calibrator_artifact(
        {"selected_method": "temperature", "fitted_params": {"temperature": 1.0}},
        tmp_path / "artifacts/multimodal/fusion-v2/projection/calibrator.json",
    )

    # 4. Audio-v2 + Speech-ASR-v2 synthetic checkpoints
    aud_cfg = load_audio_config(Path("configs/models/audio-v2.yaml"))
    aud_cfg.update({"d_model": 32, "layers": 1})
    aud_model = AudioConformerTiny(aud_cfg)
    aud_ckpt = tmp_path / "artifacts/audio/audio-v2/checkpoint.pt"
    save_checkpoint({"config": aud_cfg, "state_dict": aud_model.state_dict()}, aud_ckpt)
    save_calibrator_artifact(
        {"selected_method": "temperature", "fitted_params": {"temperature": 1.0}},
        tmp_path / "artifacts/audio/audio-v2/calibrator.json",
    )
    asr_model = CTCAudioASR(aud_cfg)
    asr_ckpt = tmp_path / "artifacts/audio/audio-v2/asr/checkpoint.pt"
    save_checkpoint({"config": aud_cfg, "state_dict": asr_model.state_dict()}, asr_ckpt)

    pool = stage3_experts(root=tmp_path, require_real_checkpoints=True)
    assert isinstance(pool["gnn-v2"], GraphNeuralExpert)
    assert isinstance(pool["vision-v2"], VisionExpert)
    assert isinstance(pool["visual-fusion-v2"], VisualReasoningExpert)
    assert isinstance(pool["audio-v2"], AudioExpert)
    assert isinstance(pool["speech-asr-v2"], SpeechASRExpert)

    # Valid modality payloads
    g_res = pool["gnn-v2"].answer(
        "t-gnn",
        json.dumps(
            {
                "modality": "graph",
                "features": np.zeros((3, 8)).tolist(),
                "adjacency": [[0, 1, 0], [1, 0, 1], [0, 1, 0]],
                "target_node": 1,
            }
        ),
    )
    v_res = pool["vision-v2"].answer(
        "t-vis",
        json.dumps({"modality": "vision", "image": np.zeros((28, 28)).tolist()}),
    )
    f_res = pool["visual-fusion-v2"].answer(
        "t-vqa",
        json.dumps(
            {
                "modality": "visual_qa",
                "image": np.zeros((56, 56)).tolist(),
                "question": "What garment is in the top-left?",
            }
        ),
    )
    a_res = pool["audio-v2"].answer(
        "t-aud",
        json.dumps({"modality": "audio", "waveform": [0.1] * 320}),
    )
    s_res = pool["speech-asr-v2"].answer(
        "t-asr",
        json.dumps({"modality": "speech_asr", "waveform": [0.1] * 640}),
    )

    for res in (g_res, v_res, f_res, a_res, s_res):
        assert res.status == "ok"
        assert res.answer is not None
        assert res.metadata["active_parameters"] > 0
        assert res.to_dict()["schema_version"] == "1.0"
    for res in (g_res, v_res, f_res, a_res):
        assert res.calibrated_confidence is not None

    # Malformed / NaN inputs fail cleanly with structured status="error"
    bad_v = pool["vision-v2"].answer(
        "t-bad-vis", json.dumps({"modality": "vision", "image": [[1.0, 2.0]]})
    )
    bad_a = pool["audio-v2"].answer(
        "t-bad-aud", json.dumps({"modality": "audio", "waveform": [float("nan")] * 32})
    )
    assert bad_v.status == "error"
    assert bad_a.status == "error"
    assert torch.is_tensor(torch.tensor(1))
    assert yaml.safe_dump({"ok": True})


def test_untagged_structural_dispatch_and_core_json_guards(tmp_path: Path) -> None:
    # Explicit modality tags remain exact
    explicit_vis = json.dumps({"modality": "vision", "image": []})
    explicit_aud = json.dumps({"modality": "audio", "waveform": [0.1]})
    assert _parse_modality_payload(explicit_vis, "vision")[0] == "ok"
    assert _parse_modality_payload(explicit_aud, "speech_asr")[0] == "not_applicable"

    # Untagged structural dispatch works without leaking ground-truth modality
    graph_payload = json.dumps({"features": [[0.0] * 16], "adjacency": [[1]], "target_node": 0})
    vision_payload = json.dumps({"image": [[0] * 28] * 28})
    vqa_payload = json.dumps(
        {"image": [[0] * 56] * 56, "question": "What garment is in the top-left?"}
    )
    wav_payload = json.dumps({"waveform": [0.1] * 320, "sample_rate": 8000})

    assert _parse_modality_payload(graph_payload, "graph")[0] == "ok"
    assert _parse_modality_payload(graph_payload, "vision")[0] == "not_applicable"

    assert _parse_modality_payload(vision_payload, "vision")[0] == "ok"
    assert _parse_modality_payload(vision_payload, "visual_qa")[0] == "not_applicable"

    assert _parse_modality_payload(vqa_payload, "visual_qa")[0] == "ok"
    assert _parse_modality_payload(vqa_payload, "vision")[0] == "not_applicable"

    # Both audio specialists accept untagged waveforms cleanly
    assert _parse_modality_payload(wav_payload, "audio")[0] == "ok"
    assert _parse_modality_payload(wav_payload, "speech_asr")[0] == "ok"

    # Corrupt/partial untagged payloads emit structured error
    assert _parse_modality_payload('{"waveform": [0.1, 0.2', "audio")[0] == "error"
    assert _parse_modality_payload('{"waveform": [0.1, 0.2', "speech_asr")[0] == "error"
    assert _parse_modality_payload(json.dumps({"features": [[0.0]]}), "graph")[0] == "error"
    assert _parse_modality_payload('{"image": [[0.1]', "vision")[0] == "error"

    # Core specialists reject structured JSON payloads cleanly as not_applicable
    train_rec = {
        "prompt": "good kind",
        "category": "language_classification",
        "answer": "positive",
    }
    pool = all_experts(
        train_records=[train_rec],
        root=tmp_path,
        require_real_checkpoints=False,
    )
    assert set(pool) == {
        "symbolic",
        "wtable-lm",
        "neuro-symbolic",
        "transformer-mla",
        "mamba2-ssd",
        "hybrid-8-1",
        "gnn-v2",
        "vision-v2",
        "visual-fusion-v2",
        "audio-v2",
        "speech-asr-v2",
    }
    for payload in (graph_payload, vision_payload, vqa_payload, wav_payload, '{"waveform": [0.1'):
        for core_id in (
            "symbolic",
            "wtable-lm",
            "neuro-symbolic",
            "transformer-mla",
            "mamba2-ssd",
            "hybrid-8-1",
        ):
            res = pool[core_id].answer(f"chk-{core_id}", payload)
            assert res.status == "not_applicable"
            assert res.metadata["active_parameters"] == 0

    with pytest.raises(ValueError, match="require_real_checkpoints"):
        all_experts(root=tmp_path, require_real_checkpoints=True)
