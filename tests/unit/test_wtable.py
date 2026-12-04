from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from hai.memory.wtable import (
    NUM_CHANNELS,
    VerifiedEditOverlay,
    VerifiedEditRecord,
    WTableGovernanceError,
    compile_wtable_from_token_sequences,
    load_wtable_bank,
    save_wtable_bank,
)


def test_wtable_compiles_18_channels_from_train_only(tmp_path: Path) -> None:
    with pytest.raises(WTableGovernanceError, match="split='train'"):
        compile_wtable_from_token_sequences([[1, 2, 3]], vocab_size=16, split="validation")

    sequences = [[1, 2, 3, 4, 5, 6, 7], [1, 2, 3, 4, 8, 9, 10], [2, 3, 4, 5, 6, 7, 1]]
    bank = compile_wtable_from_token_sequences(
        sequences, vocab_size=16, split="train", top_k=4, num_buckets=64
    )

    batch_ids = np.array([[1, 2, 3, 4, 5]], dtype=np.int64)
    cand_ids, cand_scores = bank.query_top_k_batch(batch_ids, top_k=4)
    assert cand_ids.shape == (1, 5, NUM_CHANNELS, 4)
    assert cand_scores.shape == (1, 5, NUM_CHANNELS, 4)
    assert NUM_CHANNELS == 18

    # Save and reload with SHA-256 verification
    out_dir = tmp_path / "wtable"
    save_wtable_bank(bank, out_dir)
    reloaded = load_wtable_bank(out_dir)
    r_ids, r_scores = reloaded.query_top_k_batch(batch_ids, top_k=4)
    assert np.array_equal(cand_ids, r_ids)
    assert np.allclose(cand_scores, r_scores)

    # Corrupt archive -> load_wtable_bank must fail closed before np.load
    (out_dir / "tables.npz").write_bytes(b"corrupted")
    with pytest.raises(WTableGovernanceError, match="SHA-256 mismatch"):
        load_wtable_bank(out_dir)

    # Path traversal in manifest table_file -> load_wtable_bank must fail closed
    import json

    manifest_path = out_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["table_file"] = "../outside.npz"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(WTableGovernanceError, match="unsafe table_file"):
        load_wtable_bank(out_dir)


def test_verified_edit_overlay_requires_verified_record_and_handles_multitoken() -> None:
    with pytest.raises(WTableGovernanceError, match="unverified"):
        VerifiedEditRecord(
            subject_canonical="mercury",
            key_vector=(1.0, 0.0),
            answer_tokens=(10, 11),
            provenance={"source": "untrusted"},
            verified=False,
        )

    overlay = VerifiedEditOverlay(similarity_threshold=0.8)
    overlay.add_record(
        VerifiedEditRecord(
            subject_canonical="observatory",
            aliases=("star dome",),
            key_vector=(1.0, 0.0, 0.0),
            answer_tokens=(42, 43),
            provenance={"source": "verified_log", "id": "edit-1"},
            verified=True,
        )
    )

    # Step 1 triggers via alias + cosine similarity >= 0.8
    boost1, cursor = overlay.next_token_boost("Check the star dome status", [0.95, 0.1, 0.0])
    assert boost1 is not None and boost1[0] == 42
    assert cursor is not None

    # Step 2 advances multi-token continuation cursor cleanly
    boost2, cursor2 = overlay.next_token_boost("ignored", [0.0, 1.0, 0.0], cursor=cursor)
    assert boost2 is not None and boost2[0] == 43
    assert cursor2 is None

    # Low cosine similarity fails to trigger
    miss, _ = overlay.next_token_boost("Check observatory", [0.0, 1.0, 0.0])
    assert miss is None
