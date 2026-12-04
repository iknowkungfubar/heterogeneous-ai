from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

import numpy as np


class StackSymbol(StrEnum):
    """LIFO stack symbols tracking nested JSON & formal expression structure."""

    ROOT = "Root"
    JSON_OBJECT = "JsonObject"
    JSON_ARRAY = "JsonArray"
    JSON_STRING = "JsonString"
    PAREN_GROUP = "ParenGroup"


_SCHEMA_REQUIRED_KEYS: dict[str, frozenset[str]] = {
    "direct_answer": frozenset({"answer"}),
    "formal_expr": frozenset({"op", "formal_expr"}),
    "formalizer": frozenset({"op", "formal_expr"}),
    "generic_json": frozenset(),
}

_SCHEMA_ALLOWED_KEYS: dict[str, frozenset[str] | None] = {
    "direct_answer": frozenset({"answer"}),
    "formal_expr": frozenset({"op", "formal_expr"}),
    "formalizer": frozenset({"op", "formal_expr"}),
    "generic_json": None,
}

_FORMAL_ALLOWED_CHARS = frozenset(
    "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ_+*/().,<>=:-> \t"
)
_BOOL_NULL_PREFIXES = ("true", "false", "null")


@dataclass(frozen=True)
class PDAState:
    """Immutable per-request Pushdown Automaton state (Eq. 13)."""

    schema: str = "direct_answer"
    stack: tuple[StackSymbol, ...] = (StackSymbol.ROOT,)
    container_stack: tuple[str, ...] = ()
    phase: str = "START"
    key_buf: str = ""
    current_key: str = ""
    literal_buf: str = ""
    escaped: bool = False
    emitted_keys: frozenset[str] = frozenset()
    grounded_numbers: frozenset[str] | None = None

    @property
    def active_block(self) -> StackSymbol:
        return self.stack[-1] if self.stack else StackSymbol.ROOT

    def is_accepting(self) -> bool:
        required = _SCHEMA_REQUIRED_KEYS.get(self.schema, frozenset())
        return (
            self.phase == "DONE"
            and self.stack == (StackSymbol.ROOT,)
            and required.issubset(self.emitted_keys)
        )


def _after_value_phase(container_stack: tuple[str, ...]) -> str:
    if not container_stack:
        return "DONE"
    return (
        "OBJ_EXPECT_COMMA_OR_END"
        if container_stack[-1] == "OBJECT"
        else "ARR_EXPECT_COMMA_OR_END"
    )


def _begin_value(state: PDAState, ch: str) -> PDAState | None:
    if ch in (" ", "\t", "\n", "\r"):
        return state
    if ch == '"':
        return PDAState(
            schema=state.schema,
            stack=(*state.stack, StackSymbol.JSON_STRING),
            container_stack=state.container_stack,
            phase="VAL_STRING",
            current_key=state.current_key,
            emitted_keys=state.emitted_keys,
            grounded_numbers=state.grounded_numbers,
        )
    if ch == "{":
        return PDAState(
            schema=state.schema,
            stack=(*state.stack, StackSymbol.JSON_OBJECT),
            container_stack=(*state.container_stack, "OBJECT"),
            phase="OBJ_EXPECT_KEY_OR_END",
            emitted_keys=state.emitted_keys,
            grounded_numbers=state.grounded_numbers,
        )
    if ch == "[":
        return PDAState(
            schema=state.schema,
            stack=(*state.stack, StackSymbol.JSON_ARRAY),
            container_stack=(*state.container_stack, "ARRAY"),
            phase="ARR_EXPECT_VAL_OR_END",
            current_key=state.current_key,
            emitted_keys=state.emitted_keys,
            grounded_numbers=state.grounded_numbers,
        )
    if ch == "-" or ch.isdigit():
        return PDAState(
            schema=state.schema,
            stack=state.stack,
            container_stack=state.container_stack,
            phase="VAL_NUMBER",
            current_key=state.current_key,
            literal_buf=ch,
            emitted_keys=state.emitted_keys,
            grounded_numbers=state.grounded_numbers,
        )
    if ch in ("t", "f", "n"):
        return PDAState(
            schema=state.schema,
            stack=state.stack,
            container_stack=state.container_stack,
            phase="VAL_BOOL_NULL",
            current_key=state.current_key,
            literal_buf=ch,
            emitted_keys=state.emitted_keys,
            grounded_numbers=state.grounded_numbers,
        )
    return None


def _grounded_numbers_ok(text: str, grounded: frozenset[str], *, closing: bool) -> bool:
    """Enforce that numeric literals inside formal_expr remain grounded in prompt numbers."""
    spans = list(re.finditer(r"\d+(?:\.\d*)?", text))
    for match in spans:
        tok = match.group(0)
        if not closing and match.end() == len(text):
            if not any(g.startswith(tok) for g in grounded):
                return False
        else:
            if tok.endswith(".") or tok not in grounded:
                return False
    return True


def _is_valid_number_complete(buf: str) -> bool:
    if not buf or buf == "-" or buf.endswith((".", "e", "E", "+", "-")):
        return False
    try:
        float(buf)
    except ValueError:
        return False
    return True


def advance_char(state: PDAState, ch: str) -> PDAState | None:
    """Advance the LIFO-stack PDA by a single character; return None if invalid."""
    phase = state.phase

    if phase == "DONE":
        return state if ch in (" ", "\t", "\n", "\r") else None

    if phase == "START":
        if ch in (" ", "\t", "\n", "\r"):
            return state
        if ch == "{":
            return PDAState(
                schema=state.schema,
                stack=(*state.stack, StackSymbol.JSON_OBJECT),
                container_stack=("OBJECT",),
                phase="OBJ_EXPECT_KEY_OR_END",
                grounded_numbers=state.grounded_numbers,
            )
        return None

    if phase == "OBJ_EXPECT_KEY_OR_END":
        if ch in (" ", "\t", "\n", "\r"):
            return state
        if ch == '"':
            return PDAState(
                schema=state.schema,
                stack=(*state.stack, StackSymbol.JSON_STRING),
                container_stack=state.container_stack,
                phase="OBJ_KEY",
                emitted_keys=state.emitted_keys,
                grounded_numbers=state.grounded_numbers,
            )
        if ch == "}":
            required = _SCHEMA_REQUIRED_KEYS.get(state.schema, frozenset())
            if len(state.container_stack) == 1 and not required.issubset(state.emitted_keys):
                return None
            if not state.stack or state.stack[-1] != StackSymbol.JSON_OBJECT:
                return None
            new_containers = state.container_stack[:-1]
            return PDAState(
                schema=state.schema,
                stack=state.stack[:-1],
                container_stack=new_containers,
                phase=_after_value_phase(new_containers),
                emitted_keys=state.emitted_keys,
                grounded_numbers=state.grounded_numbers,
            )
        return None

    if phase == "OBJ_KEY":
        if state.escaped:
            return PDAState(
                schema=state.schema,
                stack=state.stack,
                container_stack=state.container_stack,
                phase="OBJ_KEY",
                key_buf=state.key_buf + ch,
                escaped=False,
                emitted_keys=state.emitted_keys,
                grounded_numbers=state.grounded_numbers,
            )
        if ch == "\\":
            return PDAState(
                schema=state.schema,
                stack=state.stack,
                container_stack=state.container_stack,
                phase="OBJ_KEY",
                key_buf=state.key_buf,
                escaped=True,
                emitted_keys=state.emitted_keys,
                grounded_numbers=state.grounded_numbers,
            )
        if ch == '"':
            if not state.key_buf:
                return None
            allowed = _SCHEMA_ALLOWED_KEYS.get(state.schema)
            if (
                len(state.container_stack) == 1
                and allowed is not None
                and (state.key_buf not in allowed or state.key_buf in state.emitted_keys)
            ):
                return None
            if not state.stack or state.stack[-1] != StackSymbol.JSON_STRING:
                return None
            return PDAState(
                schema=state.schema,
                stack=state.stack[:-1],
                container_stack=state.container_stack,
                phase="OBJ_EXPECT_COLON",
                current_key=state.key_buf,
                emitted_keys=state.emitted_keys | {state.key_buf},
                grounded_numbers=state.grounded_numbers,
            )
        if ord(ch) < 0x20:
            return None
        next_key = state.key_buf + ch
        allowed = _SCHEMA_ALLOWED_KEYS.get(state.schema)
        if len(state.container_stack) == 1 and allowed is not None:
            if not any(
                k.startswith(next_key) and k not in state.emitted_keys for k in allowed
            ):
                return None
        return PDAState(
            schema=state.schema,
            stack=state.stack,
            container_stack=state.container_stack,
            phase="OBJ_KEY",
            key_buf=next_key,
            emitted_keys=state.emitted_keys,
            grounded_numbers=state.grounded_numbers,
        )

    if phase == "OBJ_EXPECT_COLON":
        if ch in (" ", "\t", "\n", "\r"):
            return state
        if ch == ":":
            return PDAState(
                schema=state.schema,
                stack=state.stack,
                container_stack=state.container_stack,
                phase="OBJ_EXPECT_VAL",
                current_key=state.current_key,
                emitted_keys=state.emitted_keys,
                grounded_numbers=state.grounded_numbers,
            )
        return None

    if phase == "OBJ_EXPECT_VAL":
        return _begin_value(state, ch)

    if phase == "ARR_EXPECT_VAL_OR_END":
        if ch in (" ", "\t", "\n", "\r"):
            return state
        if ch == "]":
            if not state.stack or state.stack[-1] != StackSymbol.JSON_ARRAY:
                return None
            new_containers = state.container_stack[:-1]
            return PDAState(
                schema=state.schema,
                stack=state.stack[:-1],
                container_stack=new_containers,
                phase=_after_value_phase(new_containers),
                emitted_keys=state.emitted_keys,
                grounded_numbers=state.grounded_numbers,
            )
        return _begin_value(state, ch)

    if phase == "VAL_STRING":
        is_formal_schema = state.schema in {"formal_expr", "formalizer"}
        is_formal = is_formal_schema and state.current_key == "formal_expr"
        is_op = is_formal_schema and state.current_key == "op"
        if state.escaped:
            if is_formal or is_op:
                return None
            return PDAState(
                schema=state.schema,
                stack=state.stack,
                container_stack=state.container_stack,
                phase="VAL_STRING",
                current_key=state.current_key,
                literal_buf=state.literal_buf + ch,
                escaped=False,
                emitted_keys=state.emitted_keys,
                grounded_numbers=state.grounded_numbers,
            )
        if ch == "\\":
            if is_formal or is_op:
                return None
            return PDAState(
                schema=state.schema,
                stack=state.stack,
                container_stack=state.container_stack,
                phase="VAL_STRING",
                current_key=state.current_key,
                literal_buf=state.literal_buf,
                escaped=True,
                emitted_keys=state.emitted_keys,
                grounded_numbers=state.grounded_numbers,
            )
        if ch == '"':
            # Must close all nested PAREN_GROUPs before closing formal_expr string!
            if not state.stack or state.stack[-1] != StackSymbol.JSON_STRING:
                return None
            if (is_formal or is_op) and not state.literal_buf.strip():
                return None
            if (
                is_formal
                and state.grounded_numbers is not None
                and not _grounded_numbers_ok(
                    state.literal_buf, state.grounded_numbers, closing=True
                )
            ):
                return None
            return PDAState(
                schema=state.schema,
                stack=state.stack[:-1],
                container_stack=state.container_stack,
                phase=_after_value_phase(state.container_stack),
                emitted_keys=state.emitted_keys,
                grounded_numbers=state.grounded_numbers,
            )
        if ord(ch) < 0x20:
            return None
        if is_op:
            if not ("a" <= ch <= "z" or ch == "_"):
                return None
            return PDAState(
                schema=state.schema,
                stack=state.stack,
                container_stack=state.container_stack,
                phase="VAL_STRING",
                current_key=state.current_key,
                literal_buf=state.literal_buf + ch,
                emitted_keys=state.emitted_keys,
                grounded_numbers=state.grounded_numbers,
            )
        if is_formal:
            if ch not in _FORMAL_ALLOWED_CHARS:
                return None
            next_stack = state.stack
            if ch == "(":
                next_stack = (*state.stack, StackSymbol.PAREN_GROUP)
            elif ch == ")":
                if not state.stack or state.stack[-1] != StackSymbol.PAREN_GROUP:
                    return None
                next_stack = state.stack[:-1]
            next_lit = state.literal_buf + ch
            if "__" in next_lit:
                return None
            if (
                state.grounded_numbers is not None
                and not _grounded_numbers_ok(next_lit, state.grounded_numbers, closing=False)
            ):
                return None
            return PDAState(
                schema=state.schema,
                stack=next_stack,
                container_stack=state.container_stack,
                phase="VAL_STRING",
                current_key=state.current_key,
                literal_buf=next_lit,
                emitted_keys=state.emitted_keys,
                grounded_numbers=state.grounded_numbers,
            )
        return PDAState(
            schema=state.schema,
            stack=state.stack,
            container_stack=state.container_stack,
            phase="VAL_STRING",
            current_key=state.current_key,
            literal_buf=state.literal_buf + ch,
            emitted_keys=state.emitted_keys,
            grounded_numbers=state.grounded_numbers,
        )

    if phase == "VAL_NUMBER":
        if ch.isdigit() or ch in (".", "e", "E", "+", "-"):
            candidate = state.literal_buf + ch
            if ch == "." and ("." in state.literal_buf or "e" in state.literal_buf.lower()):
                return None
            if ch in ("e", "E") and "e" in state.literal_buf.lower():
                return None
            if ch in ("+", "-") and state.literal_buf[-1:] not in ("e", "E"):
                return None
            return PDAState(
                schema=state.schema,
                stack=state.stack,
                container_stack=state.container_stack,
                phase="VAL_NUMBER",
                current_key=state.current_key,
                literal_buf=candidate,
                emitted_keys=state.emitted_keys,
                grounded_numbers=state.grounded_numbers,
            )
        if not _is_valid_number_complete(state.literal_buf):
            return None
        after = PDAState(
            schema=state.schema,
            stack=state.stack,
            container_stack=state.container_stack,
            phase=_after_value_phase(state.container_stack),
            emitted_keys=state.emitted_keys,
            grounded_numbers=state.grounded_numbers,
        )
        return advance_char(after, ch)

    if phase == "VAL_BOOL_NULL":
        candidate = state.literal_buf + ch
        if any(target.startswith(candidate) for target in _BOOL_NULL_PREFIXES):
            return PDAState(
                schema=state.schema,
                stack=state.stack,
                container_stack=state.container_stack,
                phase="VAL_BOOL_NULL",
                current_key=state.current_key,
                literal_buf=candidate,
                emitted_keys=state.emitted_keys,
                grounded_numbers=state.grounded_numbers,
            )
        if state.literal_buf not in _BOOL_NULL_PREFIXES:
            return None
        after = PDAState(
            schema=state.schema,
            stack=state.stack,
            container_stack=state.container_stack,
            phase=_after_value_phase(state.container_stack),
            emitted_keys=state.emitted_keys,
            grounded_numbers=state.grounded_numbers,
        )
        return advance_char(after, ch)

    if phase == "OBJ_EXPECT_COMMA_OR_END":
        if ch in (" ", "\t", "\n", "\r"):
            return state
        if ch == ",":
            return PDAState(
                schema=state.schema,
                stack=state.stack,
                container_stack=state.container_stack,
                phase="OBJ_EXPECT_KEY_OR_END",
                emitted_keys=state.emitted_keys,
                grounded_numbers=state.grounded_numbers,
            )
        if ch == "}":
            required = _SCHEMA_REQUIRED_KEYS.get(state.schema, frozenset())
            if len(state.container_stack) == 1 and not required.issubset(state.emitted_keys):
                return None
            if not state.stack or state.stack[-1] != StackSymbol.JSON_OBJECT:
                return None
            new_containers = state.container_stack[:-1]
            return PDAState(
                schema=state.schema,
                stack=state.stack[:-1],
                container_stack=new_containers,
                phase=_after_value_phase(new_containers),
                emitted_keys=state.emitted_keys,
                grounded_numbers=state.grounded_numbers,
            )
        return None

    if phase == "ARR_EXPECT_COMMA_OR_END":
        if ch in (" ", "\t", "\n", "\r"):
            return state
        if ch == ",":
            return PDAState(
                schema=state.schema,
                stack=state.stack,
                container_stack=state.container_stack,
                phase="ARR_EXPECT_VAL_OR_END",
                emitted_keys=state.emitted_keys,
                grounded_numbers=state.grounded_numbers,
            )
        if ch == "]":
            if not state.stack or state.stack[-1] != StackSymbol.JSON_ARRAY:
                return None
            new_containers = state.container_stack[:-1]
            return PDAState(
                schema=state.schema,
                stack=state.stack[:-1],
                container_stack=new_containers,
                phase=_after_value_phase(new_containers),
                emitted_keys=state.emitted_keys,
                grounded_numbers=state.grounded_numbers,
            )
        return None

    return None


def advance_string(state: PDAState, text: str) -> PDAState | None:
    cur: PDAState | None = state
    for ch in text:
        if cur is None:
            return None
        cur = advance_char(cur, ch)
    return cur


class TokenPrefixMap:
    """Cached token-ID-to-string map avoiding online detokenization (AgentSpec)."""

    def __init__(
        self,
        id_to_piece: list[str],
        *,
        eos_id: int | None = None,
        special_ids: set[int] | None = None,
    ) -> None:
        self.id_to_piece = list(id_to_piece)
        self.vocab_size = len(self.id_to_piece)
        self.eos_id = eos_id
        self.special_ids = set(special_ids or set())
        if eos_id is not None:
            self.special_ids.add(eos_id)

    @classmethod
    def from_vocab_dict(
        cls,
        id_to_str: dict[int, str],
        *,
        eos_id: int | None = None,
        special_ids: set[int] | None = None,
    ) -> TokenPrefixMap:
        size = (max(id_to_str) + 1) if id_to_str else 0
        pieces = [""] * size
        for tid, piece in id_to_str.items():
            pieces[tid] = piece
        return cls(pieces, eos_id=eos_id, special_ids=special_ids)

    @classmethod
    def from_tokenizer(cls, tok: Any) -> TokenPrefixMap:
        size = tok.get_vocab_size()
        special_tokens = {"<pad>", "<unk>", "<bos>", "<eos>"}
        special_ids: set[int] = set()
        for name in special_tokens:
            tid = tok.token_to_id(name)
            if tid is not None:
                special_ids.add(int(tid))
        eos_id = tok.token_to_id("<eos>")
        pieces: list[str] = []
        for idx in range(size):
            if idx in special_ids:
                pieces.append("")
            else:
                decoded = tok.decode([idx], skip_special_tokens=False)
                if "\ufffd" in decoded:
                    special_ids.add(idx)
                    pieces.append("")
                else:
                    pieces.append(decoded)
        return cls(
            pieces,
            eos_id=int(eos_id) if eos_id is not None else None,
            special_ids=special_ids,
        )

    @classmethod
    def from_tokenizer_file(cls, tokenizer_path: Path) -> TokenPrefixMap:
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(str(tokenizer_path))
        return cls.from_tokenizer(tok)


_FALLBACK_SEED_CORPUS: tuple[str, ...] = (
    '{"answer": "positive"} {"answer": "negative"} {"answer": "library"}',
    '{"answer": "greenhouse"} {"answer": "observatory"} {"answer": "courtyard"}',
    '{"op": "arithmetic", "formal_expr": "6 * 5 - 3"}',
    '{"op": "linear_equations", "formal_expr": "4*x + 15 = 31"}',
    '{"op": "unit_conversion", "formal_expr": "convert 15 km to m"}',
    '{"op": "date_arithmetic", "formal_expr": "2026-05-14 + 12 days"}',
    '{"op": "arithmetic", "formal_expr": "12 * 8 + 7"}',
    '{"op": "linear_equations", "formal_expr": "3*x - 5 = 16"}',
    '{"op": "unit_conversion", "formal_expr": "convert 18 h to min"}',
    '{"op": "date_arithmetic", "formal_expr": "2026-09-22 - 14 days"}',
    "positive negative yes no true false",
    "0123456789 +-*/()=.,:_{}\"[]",
    "Story: Question: Options: arithmetic linear_equations unit_conversion date_arithmetic",
)
_FALLBACK_BPE_CACHE: tuple[Any, TokenPrefixMap] | None = None


def build_fallback_bpe_assets() -> tuple[Any, TokenPrefixMap]:
    """Build a deterministic in-memory ByteLevel BPE fallback for fresh clones without artifacts."""
    global _FALLBACK_BPE_CACHE
    if _FALLBACK_BPE_CACHE is not None:
        return _FALLBACK_BPE_CACHE

    from tokenizers import Tokenizer
    from tokenizers.decoders import ByteLevel as ByteLevelDecoder
    from tokenizers.models import BPE
    from tokenizers.pre_tokenizers import ByteLevel
    from tokenizers.trainers import BpeTrainer

    tok = Tokenizer(BPE(unk_token="<unk>", byte_fallback=True))
    tok.pre_tokenizer = ByteLevel(add_prefix_space=False)
    tok.decoder = ByteLevelDecoder()
    trainer = BpeTrainer(
        vocab_size=512,
        special_tokens=["<pad>", "<unk>", "<bos>", "<eos>"],
        initial_alphabet=ByteLevel.alphabet(),
        show_progress=False,
    )
    tok.train_from_iterator(_FALLBACK_SEED_CORPUS, trainer=trainer)
    pmap = TokenPrefixMap.from_tokenizer(tok)
    _FALLBACK_BPE_CACHE = (tok, pmap)
    return tok, pmap


def load_or_build_bpe_assets(tokenizer_path: Path) -> tuple[Any, TokenPrefixMap, bool]:
    """Load canonical tokenizer assets when present on disk, or use deterministic fallback."""
    if tokenizer_path.is_file():
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(str(tokenizer_path))
        return tok, TokenPrefixMap.from_tokenizer(tok), True
    tok, pmap = build_fallback_bpe_assets()
    return tok, pmap, False


def compute_redundancy_score(c: int, n: int, g_min: float = 0.1) -> float:
    """Redundancy score g(c, n) from Eqs. (14)-(15): g(c, 0) = 0."""
    if n <= 0:
        return 0.0
    c_clamped = min(max(0, c), n)
    p_n = g_min + (1.0 - g_min) * (1.0 - math.exp(1.0 - float(n)))
    return (float(c_clamped) / float(n)) * p_n


def allocate_speculative_budgets(
    g_scores: list[float],
    forced_counts: list[int],
    alpha: int,
    eps: float = 1e-8,
) -> list[int]:
    """Allocate total batch draft budget alpha across bz requests (Eq. 16)."""
    if len(g_scores) != len(forced_counts):
        raise ValueError("g_scores and forced_counts must have identical length")
    denom = max(eps, sum(max(0.0, float(g)) for g in g_scores))
    budgets: list[int] = []
    for g_i, ct_i in zip(g_scores, forced_counts, strict=True):
        alloc = math.floor(float(alpha) * (max(0.0, float(g_i)) / denom))
        budgets.append(max(int(ct_i), int(alloc)))
    return budgets


class StructureIsolatedDraftCache:
    """Draft cache H(agent_id, phase, block) isolated by LIFO stack block."""

    def __init__(self, g_min: float = 0.1) -> None:
        self.g_min = g_min
        self._history: dict[tuple[str, str, StackSymbol], list[tuple[int, ...]]] = defaultdict(list)

    def record_continuation(
        self, agent_id: str, state: PDAState, tokens: tuple[int, ...]
    ) -> None:
        if not tokens:
            return
        key = (agent_id, state.phase, state.active_block)
        self._history[key].append(tuple(tokens))

    def query_draft_and_redundancy(
        self, agent_id: str, state: PDAState
    ) -> tuple[tuple[int, ...], float]:
        key = (agent_id, state.phase, state.active_block)
        entries = self._history.get(key, [])
        n = len(entries)
        if n == 0:
            return (), compute_redundancy_score(0, 0, g_min=self.g_min)
        first_tok_counts = Counter(entry[0] for entry in entries)
        top_first, _ = first_tok_counts.most_common(1)[0]
        matching = [entry for entry in entries if entry[0] == top_first]
        seq_counts = Counter(matching)
        best_seq, count = seq_counts.most_common(1)[0]
        return best_seq, compute_redundancy_score(count, n, g_min=self.g_min)


class PDAConstrainedDecoder:
    """Grammar-constrained LIFO-stack PDA decoder with per-request isolation."""

    def __init__(self, prefix_map: TokenPrefixMap, schema: str = "direct_answer") -> None:
        self.prefix_map = prefix_map
        self.schema = schema
        self.requests: dict[str, PDAState] = {}
        self.draft_cache = StructureIsolatedDraftCache()
        self._mask_cache: dict[tuple[Any, ...], np.ndarray] = {}
        self._grounded_mask_cache: dict[tuple[Any, ...], np.ndarray] = {}

    def start_request(
        self,
        request_id: str,
        schema: str | None = None,
        *,
        grounded_numbers: frozenset[str] | None = None,
    ) -> PDAState:
        state = PDAState(
            schema=schema or self.schema,
            grounded_numbers=grounded_numbers,
        )
        self.requests[request_id] = state
        return state

    def get_state(self, request_id: str) -> PDAState:
        return self.requests.setdefault(request_id, PDAState(schema=self.schema))

    def step_request(self, request_id: str, token_id: int) -> PDAState:
        state = self.get_state(request_id)
        if token_id == self.prefix_map.eos_id:
            if not state.is_accepting():
                raise ValueError("cannot emit <eos> in non-accepting PDA state")
            return state
        if token_id in self.prefix_map.special_ids:
            raise ValueError(f"special token {token_id} is invalid inside JSON")
        piece = self.prefix_map.id_to_piece[token_id]
        nxt = advance_string(state, piece)
        if nxt is None:
            raise ValueError(f"token {token_id} ({piece!r}) violates PDA grammar")
        self.requests[request_id] = nxt
        return nxt

    def allowed_token_mask(self, state: PDAState) -> np.ndarray:
        """Compute boolean mask over vocabulary of tokens valid from `state`."""
        # Key excludes literal_buf except for phases where literal_buf constrains next chars.
        if (
            state.grounded_numbers is not None
            and state.phase == "VAL_STRING"
            and state.current_key == "formal_expr"
        ):
            tail_match = re.search(r"\d+(?:\.\d*)?$", state.literal_buf)
            tail_num = tail_match.group(0) if tail_match else ""
            val_buf_key: Any = (
                state.grounded_numbers,
                bool(state.literal_buf.strip()),
                state.literal_buf.endswith("_"),
                tail_num,
            )
        else:
            val_buf_key = (
                state.literal_buf
                if state.phase in {"VAL_NUMBER", "VAL_BOOL_NULL"}
                else (
                    "nonempty"
                    if (state.phase == "VAL_STRING" and state.literal_buf.strip())
                    else ""
                )
            )
        cache_key = (
            state.schema,
            state.stack,
            state.container_stack,
            state.phase,
            state.key_buf if state.phase == "OBJ_KEY" else "",
            state.current_key if state.phase in {"VAL_STRING", "OBJ_EXPECT_VAL"} else "",
            val_buf_key,
            state.escaped,
            state.emitted_keys,
        )
        target_cache = (
            self._mask_cache if state.grounded_numbers is None else self._grounded_mask_cache
        )
        cached = target_cache.get(cache_key)
        if cached is not None:
            return cached

        mask = np.zeros(self.prefix_map.vocab_size, dtype=bool)
        accepting = state.is_accepting()
        if self.prefix_map.eos_id is not None and accepting:
            mask[self.prefix_map.eos_id] = True

        for tid, piece in enumerate(self.prefix_map.id_to_piece):
            if tid in self.prefix_map.special_ids or not piece:
                continue
            if advance_string(state, piece) is not None:
                mask[tid] = True

        if state.grounded_numbers is None:
            if len(self._mask_cache) < 2048:
                self._mask_cache[cache_key] = mask
        else:
            if len(self._grounded_mask_cache) >= 256:
                self._grounded_mask_cache.clear()
            self._grounded_mask_cache[cache_key] = mask
        return mask

    def forced_continuation_tokens(
        self, state: PDAState, max_forced: int = 8
    ) -> list[int]:
        """Count/collect deterministic grammar-forced continuation tokens |CT_i*|."""
        forced: list[int] = []
        cur = state
        for _ in range(max_forced):
            mask = self.allowed_token_mask(cur)
            valid_ids = np.flatnonzero(mask)
            if len(valid_ids) != 1:
                break
            tid = int(valid_ids[0])
            if tid == self.prefix_map.eos_id:
                break
            nxt = advance_string(cur, self.prefix_map.id_to_piece[tid])
            if nxt is None:
                break
            forced.append(tid)
            cur = nxt
        return forced

    def decode_from_score_fn(
        self,
        request_id: str,
        score_next_tokens_fn: Callable[[list[int]], np.ndarray],
        *,
        schema: str | None = None,
        max_tokens: int = 48,
        allowed_token_seqs: list[list[int]] | None = None,
        grounded_numbers: frozenset[str] | None = None,
    ) -> dict[str, Any]:
        """Run greedy PDA-constrained decoding from a next-token logit callback."""
        state = self.start_request(
            request_id, schema=schema, grounded_numbers=grounded_numbers
        )
        generated_ids: list[int] = []
        log_probs: list[float] = []
        decision_log_probs: list[float] = []
        pieces: list[str] = []

        for _ in range(max_tokens):
            mask = self.allowed_token_mask(state)
            if allowed_token_seqs is not None:
                step_idx = len(generated_ids)
                seq_mask = np.zeros(self.prefix_map.vocab_size, dtype=bool)
                for seq in allowed_token_seqs:
                    if len(seq) >= step_idx and seq[:step_idx] == generated_ids:
                        if step_idx < len(seq):
                            seq_mask[seq[step_idx]] = True
                        elif self.prefix_map.eos_id is not None:
                            seq_mask[self.prefix_map.eos_id] = True
                mask = mask & seq_mask

            valid_ids = np.flatnonzero(mask)
            if valid_ids.size == 0:
                break

            if valid_ids.size == 1:
                next_id = int(valid_ids[0])
                step_lp = 0.0
                is_decision = False
            else:
                logits = np.asarray(score_next_tokens_fn(generated_ids), dtype=np.float64)
                masked_logits = np.where(mask, logits, -1e9)
                shifted = masked_logits - np.max(masked_logits)
                exp_vals = np.exp(np.clip(shifted, -50.0, 0.0)) * mask
                probs = exp_vals / max(float(exp_vals.sum()), 1e-12)
                next_id = int(np.argmax(masked_logits))
                step_lp = float(math.log(max(probs[next_id], 1e-12)))
                is_decision = True

            if state.is_accepting() and next_id == self.prefix_map.eos_id:
                log_probs.append(step_lp)
                if is_decision:
                    decision_log_probs.append(step_lp)
                break
            if next_id == self.prefix_map.eos_id:
                break

            piece = self.prefix_map.id_to_piece[next_id]
            nxt_state = advance_string(state, piece)
            if nxt_state is None:
                break
            generated_ids.append(next_id)
            pieces.append(piece)
            log_probs.append(step_lp)
            if is_decision:
                decision_log_probs.append(step_lp)
            self.draft_cache.record_continuation(request_id, state, (next_id,))
            state = nxt_state
            self.requests[request_id] = state
            if state.is_accepting() and self.prefix_map.eos_id is None:
                break

        raw_text = "".join(pieces).strip()
        parsed = json.loads(raw_text) if state.is_accepting() else None
        conf_lps = decision_log_probs if decision_log_probs else log_probs
        confidence = float(math.exp(sum(conf_lps) / len(conf_lps))) if conf_lps else 0.0
        return {
            "request_id": request_id,
            "valid": parsed is not None,
            "parsed": parsed,
            "text": raw_text,
            "token_ids": generated_ids,
            "confidence": confidence,
            "final_phase": state.phase,
            "final_stack": [sym.value for sym in state.stack],
        }
