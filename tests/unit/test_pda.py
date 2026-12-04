from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from hai.decoding.pda import (
    PDAConstrainedDecoder,
    PDAState,
    StackSymbol,
    StructureIsolatedDraftCache,
    TokenPrefixMap,
    advance_string,
    allocate_speculative_budgets,
    compute_redundancy_score,
    load_or_build_bpe_assets,
)


def test_pda_lifo_stack_enforces_nested_json_and_balanced_parens() -> None:
    s0 = PDAState(schema="formal_expr")
    s1 = advance_string(s0, '{"op": "linear", "formal_expr": "(2*x + 3)')
    assert s1 is not None
    assert s1.stack == (StackSymbol.ROOT, StackSymbol.JSON_OBJECT, StackSymbol.JSON_STRING)

    # Unbalanced open paren pushes PAREN_GROUP; closing quote MUST be rejected!
    s_open = advance_string(s1, " + (4")
    assert s_open is not None
    assert s_open.stack[-1] == StackSymbol.PAREN_GROUP
    assert advance_string(s_open, '"') is None

    # Closing paren pops PAREN_GROUP, allowing valid completion
    s_done = advance_string(s_open, ')"}')
    assert s_done is not None
    assert s_done.is_accepting() is True
    assert s_done.stack == (StackSymbol.ROOT,)

    # Unsafe shell/code characters are rejected in formal_expr
    assert advance_string(s1, "; import os") is None
    assert advance_string(s1, "`rm -rf`") is None


def test_pda_constrained_decoder_over_bpe_8192_prefix_map() -> None:
    tok_path = Path("artifacts/tokenizers/bpe-8192-v1/tokenizer.json")
    _, prefix_map, is_canonical = load_or_build_bpe_assets(tok_path)
    if is_canonical:
        assert prefix_map.vocab_size == 8192
    else:
        assert prefix_map.vocab_size >= 260
    assert prefix_map.eos_id is not None

    decoder = PDAConstrainedDecoder(prefix_map, schema="direct_answer")
    s0 = decoder.start_request("req-1")
    mask0 = decoder.allowed_token_mask(s0)
    assert mask0.any()
    assert not mask0[prefix_map.eos_id]  # Cannot emit EOS before closing JSON

    # Only whitespace or tokens beginning with '{' should be permitted at START
    valid_pieces = [prefix_map.id_to_piece[i] for i in np.flatnonzero(mask0)]
    assert all(piece.strip() == "" or piece.lstrip().startswith("{") for piece in valid_pieces)

    # Request isolation: req-2 has independent stack from req-1
    s2 = decoder.start_request("req-2")
    assert s2.phase == "START"


def test_pda_decode_from_score_fn_guarantees_valid_json() -> None:
    vocab = {
        0: "<eos>",
        1: "{",
        2: '"',
        3: "op",
        4: ":",
        5: "arithmetic",
        6: ",",
        7: "formal_expr",
        8: "(1+2)",
        9: "}",
        10: ";bad",
    }
    pmap = TokenPrefixMap.from_vocab_dict(vocab, eos_id=0)
    decoder = PDAConstrainedDecoder(pmap, schema="formal_expr")
    target = [1, 2, 3, 2, 4, 2, 5, 2, 6, 2, 7, 2, 4, 2, 8, 2, 9, 0]

    def noisy_scores(prefix: list[int]) -> np.ndarray:
        # Even if noisy model prefers invalid token 10 (";bad"), PDA must block it everywhere!
        scores = np.full(pmap.vocab_size, -5.0, dtype=np.float64)
        scores[10] = 99.0
        idx = len(prefix)
        if idx < len(target):
            scores[target[idx]] = 5.0
        return scores

    res = decoder.decode_from_score_fn("r1", noisy_scores, schema="formal_expr", max_tokens=24)
    assert res["valid"] is True
    assert res["parsed"] == {"op": "arithmetic", "formal_expr": "(1+2)"}
    assert json.loads(res["text"]) == {"op": "arithmetic", "formal_expr": "(1+2)"}
    assert 10 not in res["token_ids"]


def test_agentspec_redundancy_and_budget_equations() -> None:
    # Eq. (14)-(15): g(c, 0) == 0.0
    assert compute_redundancy_score(0, 0) == 0.0
    assert compute_redundancy_score(3, 0) == 0.0

    # At n=1, g(1, 1) == g_min
    assert math.isclose(compute_redundancy_score(1, 1, g_min=0.1), 0.1, rel_tol=1e-6)
    # At larger n with unanimous majority, g increases smoothly toward 1.0
    g_hi = compute_redundancy_score(5, 5, g_min=0.1)
    assert 0.9 < g_hi <= 1.0

    # Eq. (16): Cold start (all g_i = 0) degrades safely to |CT_i*|
    assert allocate_speculative_budgets([0.0, 0.0], [2, 1], alpha=12) == [2, 1]

    # Eq. (16): Total budget alpha is distributed proportionally without double-dividing by bz
    budgets = allocate_speculative_budgets([0.75, 0.25], [1, 1], alpha=12)
    assert budgets == [9, 3]

    cache = StructureIsolatedDraftCache()
    st_obj = advance_string(PDAState(schema="direct_answer"), "{")
    assert st_obj is not None
    cache.record_continuation("agent-a", st_obj, (2, 3))
    cache.record_continuation("agent-a", st_obj, (2, 3))
    draft, g_val = cache.query_draft_and_redundancy("agent-a", st_obj)
    assert draft == (2, 3)
    assert g_val > 0.1


def test_pda_grounded_numbers_constraint_blocks_ungrounded_literals() -> None:
    grounded = frozenset({"4", "15", "31"})
    s0 = PDAState(schema="formalizer", grounded_numbers=grounded)
    assert advance_string(s0, '{"op": "linear_equations", "formal_expr": "4*x + 15 = 35"}') is None
    assert advance_string(s0, '{"op": "linear_equations", "formal_expr": "4*x + 15 = 3"}') is None

    s_ok = advance_string(s0, '{"op": "linear_equations", "formal_expr": "4*x + 15 = 31"}')
    assert s_ok is not None
    assert s_ok.is_accepting() is True

    # Also test live BPE TokenPrefixMap allowed_token_mask blocks ungrounded BPE number tokens
    tok_path = Path("artifacts/tokenizers/bpe-8192-v1/tokenizer.json")
    _, pmap, _ = load_or_build_bpe_assets(tok_path)
    dec = PDAConstrainedDecoder(pmap, schema="formalizer")
    st = dec.start_request("req-g", schema="formalizer", grounded_numbers=grounded)
    st = advance_string(st, '{"op": "linear_equations", "formal_expr": "4*x + 15 = ')
    assert st is not None
    mask = dec.allowed_token_mask(st)
    valid_pieces = {pmap.id_to_piece[i] for i in np.flatnonzero(mask)}
    assert "31" in valid_pieces or "3" in valid_pieces
    assert "35" not in valid_pieces
    assert "9" not in valid_pieces
