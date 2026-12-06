from __future__ import annotations

import json
import math
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from hai.common.schema import EvidenceRef, ExpertResult
from hai.decoding.pda import (
    PDAConstrainedDecoder,
    TokenPrefixMap,
    load_or_build_bpe_assets,
)
from hai.memory.wtable import WTableBank, compile_wtable_from_token_sequences
from hai.symbolic.reasoning import (
    ReasoningResult,
    SymbolicError,
    convert_unit,
    date_add_days,
    deterministic_bfs,
    evaluate_boolean,
    exact_arithmetic,
    solve_integer_constraints,
    solve_linear_equation_text,
)

_FORMAL_OPS = frozenset(
    {
        "arithmetic",
        "linear_equations",
        "boolean_logic",
        "constraints",
        "graph_paths",
        "deterministic_sequences",
        "unit_conversion",
        "date_arithmetic",
    }
)


class ExpertAdapter(Protocol):
    expert_id: str
    model_version: str

    def answer(self, task_id: str, prompt: str) -> ExpertResult: ...


def _parse_graph_prompt(prompt: str) -> tuple[dict[str, tuple[str, ...]], str, str]:
    stripped = prompt.strip()
    if stripped.startswith("edges:") and "; path " in stripped:
        edges_part, route_part = stripped.split("; path ", maxsplit=1)
        raw_edges = edges_part.removeprefix("edges:").strip()
        adj: dict[str, set[str]] = defaultdict(set)
        for edge in raw_edges.split(","):
            item = edge.strip()
            if "->" not in item:
                raise SymbolicError(f"invalid graph edge: {item!r}")
            src, dst = (part.strip() for part in item.split("->", maxsplit=1))
            if not src or not dst:
                raise SymbolicError("graph edge endpoints must be non-empty")
            adj[src].add(dst)
            adj.setdefault(dst, set())
        parts = route_part.strip().split()
        if len(parts) != 3 or parts[1] != "to":
            raise SymbolicError("graph route must use 'path <start> to <goal>'")
        start, goal = parts[0], parts[2]
        graph = {node: tuple(sorted(neighbors)) for node, neighbors in adj.items()}
        return graph, start, goal

    if " via " in stripped and stripped.startswith("path "):
        route, middle = stripped.split(" via ", maxsplit=1)
        tokens = route.split()
        if len(tokens) != 4 or tokens[2] != "to":
            raise SymbolicError("graph route must match 'path <start> to <goal> via <nodes>'")
        _, start, _, goal = tokens
        nodes = (
            []
            if middle.strip() == "none"
            else [n.strip() for n in middle.split(",") if n.strip()]
        )
        chain = [start, *nodes, goal]
        graph = {node: (chain[idx + 1],) for idx, node in enumerate(chain[:-1])}
        graph[chain[-1]] = ()
        return graph, start, goal

    raise SymbolicError("unsupported graph prompt format")


def _solve_sequence_prompt(prompt: str) -> ReasoningResult[int]:
    stripped = prompt.strip()
    if not stripped.endswith(", ?"):
        raise SymbolicError("sequence prompt must end with ', ?'")
    raw_terms = [part.strip() for part in stripped.removesuffix(", ?").split(",")]
    if len(raw_terms) < 3:
        raise SymbolicError("sequence requires at least 3 known terms")
    values = [int(term) for term in raw_terms]
    diffs = [b - a for a, b in zip(values[:-1], values[1:], strict=True)]
    if len(set(diffs)) == 1:
        nxt = values[-1] + diffs[-1]
        return ReasoningResult(
            nxt, (f"terms: {values}", f"constant diff: {diffs[-1]}", f"next: {nxt}")
        )
    if len(diffs) >= 2:
        second_diffs = [b - a for a, b in zip(diffs[:-1], diffs[1:], strict=True)]
        if len(set(second_diffs)) == 1:
            nxt = values[-1] + diffs[-1] + second_diffs[-1]
            return ReasoningResult(
                nxt,
                (f"terms: {values}", f"second diff: {second_diffs[-1]}", f"next: {nxt}"),
            )
    raise SymbolicError("sequence difference is not constant")


def _parse_unit_prompt(prompt: str) -> tuple[float | int, str, str]:
    match = re.fullmatch(
        r"convert\s+([+-]?(?:\d+(?:\.\d+)?))\s+([A-Za-z]+)\s+to\s+([A-Za-z]+)",
        prompt.strip(),
        flags=re.IGNORECASE,
    )
    if not match:
        raise SymbolicError("unit prompt must match 'convert <value> <src> to <dst>'")
    raw_num = match.group(1)
    num: int | float = float(raw_num) if "." in raw_num else int(raw_num)
    return num, match.group(2), match.group(3)


def _parse_date_prompt(prompt: str) -> tuple[str, int]:
    match = re.fullmatch(
        r"(\d{4}-\d{2}-\d{2})\s*([+-])\s*(\d+)\s*days?",
        prompt.strip(),
        flags=re.IGNORECASE,
    )
    if not match:
        raise SymbolicError("date prompt must match 'YYYY-MM-DD +/- N days'")
    sign = 1 if match.group(2) == "+" else -1
    return match.group(1), sign * int(match.group(3))


def infer_formal_spec(prompt: str) -> tuple[str, str] | None:
    """Detect whether `prompt` is directly in one of the 8 supported formal syntaxes."""
    stripped = prompt.strip()
    if not stripped:
        return None
    if re.fullmatch(r"-?\d+\s*<=\s*x\s*<=\s*-?\d+", stripped):
        return "constraints", stripped
    if stripped.startswith("edges:") and "; path " in stripped:
        return "graph_paths", stripped
    if stripped.startswith("path ") and " via " in stripped:
        return "graph_paths", stripped
    if stripped.endswith(", ?") and re.fullmatch(r"[-0-9,\s?]+", stripped):
        return "deterministic_sequences", stripped
    if re.fullmatch(r"convert\s+[+-]?\d+(?:\.\d+)?\s+[A-Za-z]+\s+to\s+[A-Za-z]+", stripped, re.I):
        return "unit_conversion", stripped
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}\s*[+-]\s*\d+\s*days?", stripped, re.I):
        return "date_arithmetic", stripped
    if re.fullmatch(r"[A-Za-z()\s]+", stripped) and any(
        kw in stripped.lower() for kw in ("true", "false")
    ):
        return "boolean_logic", stripped
    if "=" in stripped and "x" in stripped.lower() and re.fullmatch(
        r"[0-9xX+*/().=\s-]+", stripped
    ):
        return "linear_equations", stripped
    if re.fullmatch(r"[0-9+*/().\s-]+", stripped) and any(ch.isdigit() for ch in stripped):
        return "arithmetic", stripped
    return None


def execute_formal_spec(op: str, formal_expr: str) -> ReasoningResult[Any]:
    """Execute a validated formal specification deterministically across all symbolic domains."""
    if op not in _FORMAL_OPS:
        raise SymbolicError(f"unsupported formal operation: {op!r}")
    if op == "arithmetic":
        return exact_arithmetic(formal_expr)
    if op == "linear_equations":
        return solve_linear_equation_text(formal_expr)
    if op == "boolean_logic":
        return evaluate_boolean(formal_expr)
    if op == "constraints":
        parts = [part.strip() for part in formal_expr.split("<=")]
        if len(parts) != 3 or parts[1].lower() != "x":
            raise SymbolicError("constraint expression must match 'lower <= x <= upper'")
        lower, upper = int(parts[0]), int(parts[2])
        res = solve_integer_constraints(lower, upper, ((">=", lower), ("<=", upper)))
        return ReasoningResult(list(res.value), res.trace)
    if op == "graph_paths":
        graph, start, goal = _parse_graph_prompt(formal_expr)
        res = deterministic_bfs(graph, start, goal)
        return ReasoningResult(list(res.value), res.trace)
    if op == "deterministic_sequences":
        return _solve_sequence_prompt(formal_expr)
    if op == "unit_conversion":
        val, src, dst = _parse_unit_prompt(formal_expr)
        return convert_unit(val, src, dst)
    if op == "date_arithmetic":
        date_str, delta = _parse_date_prompt(formal_expr)
        return date_add_days(date_str, delta)
    raise SymbolicError(f"unhandled formal operation: {op!r}")


_STRUCTURED_MODALITY_KEYS = frozenset(
    {"modality", "features", "adjacency", "image", "waveform"}
)
_STRUCTURED_MODALITY_HINTS = (
    '"modality"',
    '"features"',
    '"adjacency"',
    '"image"',
    '"waveform"',
    '"question"',
)


def _is_structured_modality_payload(prompt: str) -> bool:
    """Return True when `prompt` is a Stage 3 modality JSON payload (or malformed one)."""
    stripped = prompt.strip()
    if not stripped.startswith("{"):
        return False
    try:
        payload = json.loads(stripped)
    except json.JSONDecodeError:
        return any(hint in stripped for hint in _STRUCTURED_MODALITY_HINTS)
    if not isinstance(payload, dict):
        return False
    return bool(_STRUCTURED_MODALITY_KEYS & set(payload))


class SymbolicExpert:
    """Deterministic symbolic specialist covering all 8 formal operations (no prose guessing)."""

    expert_id = "symbolic"
    model_version = "symbolic-2.0"

    def answer(self, task_id: str, prompt: str) -> ExpertResult:
        started = time.perf_counter()
        if _is_structured_modality_payload(prompt):
            return _not_applicable_result(
                task_id,
                self.expert_id,
                self.model_version,
                "structured modality JSON payload belongs to Stage 3 perception/graph specialists",
                started,
            )
        spec = infer_formal_spec(prompt)
        if spec is None:
            return ExpertResult(
                schema_version="1.0",
                task_id=task_id,
                expert_id=self.expert_id,
                model_version=self.model_version,
                answer=None,
                evidence=[
                    EvidenceRef(
                        "not_applicable",
                        task_id,
                        {"reason": "unstructured natural language requires neural or formalizer"},
                    )
                ],
                latency_ms=(time.perf_counter() - started) * 1000.0,
                status="not_applicable",
                metadata={"active_parameters": 0},
            )
        op, formal_expr = spec
        try:
            result = execute_formal_spec(op, formal_expr)
        except SymbolicError as exc:
            return ExpertResult(
                schema_version="1.0",
                task_id=task_id,
                expert_id=self.expert_id,
                model_version=self.model_version,
                answer=None,
                evidence=[EvidenceRef("error", task_id, {"message": str(exc)})],
                latency_ms=(time.perf_counter() - started) * 1000.0,
                status="error",
                metadata={"active_parameters": 0, "formal_op": op},
            )
        return ExpertResult(
            schema_version="1.0",
            task_id=task_id,
            expert_id=self.expert_id,
            model_version=self.model_version,
            answer=result.value,
            raw_score=1.0,
            raw_confidence=1.0,
            evidence=[
                EvidenceRef(
                    "symbolic_trace",
                    task_id,
                    {"op": op, "formal_expr": formal_expr, "trace": result.trace},
                )
            ],
            verified=True,
            verification_type="exact_symbolic",
            latency_ms=(time.perf_counter() - started) * 1000.0,
            metadata={
                "operation_trace": list(result.trace),
                "formal_op": op,
                "formal_expr": formal_expr,
                "active_parameters": 0,
            },
        )


def _tokenize_words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9_'-]+", text.lower())


_REPO_ROOT = Path(__file__).resolve().parents[3]
_TOKENIZER_REL = Path("artifacts/tokenizers/bpe-8192-v1/tokenizer.json")
_TOKENIZER_CACHE: dict[str, Any] = {}
_PREFIX_MAP_CACHE: dict[str, TokenPrefixMap] = {}
_DECODER_CACHE: dict[tuple[int, str], PDAConstrainedDecoder] = {}
_LOADED_NEURAL_CACHE: dict[tuple[str, str], tuple[Any, Any, TokenPrefixMap, str]] = {}


def _resolve_bpe_assets(root: Path | None = None) -> tuple[Any, TokenPrefixMap]:
    """Load bpe-8192-v1 when present on disk, or fall back deterministically for fresh clones."""
    candidate = (root / _TOKENIZER_REL) if root is not None else (_REPO_ROOT / _TOKENIZER_REL)
    tok_path = candidate if candidate.is_file() else (_REPO_ROOT / _TOKENIZER_REL)
    if tok_path.is_file():
        key = str(tok_path.resolve())
        tokenizer = _TOKENIZER_CACHE.get(key)
        prefix_map = _PREFIX_MAP_CACHE.get(key)
        if tokenizer is None or prefix_map is None:
            tokenizer, prefix_map, _ = load_or_build_bpe_assets(tok_path.resolve())
            _TOKENIZER_CACHE[key] = tokenizer
            _PREFIX_MAP_CACHE[key] = prefix_map
        return tokenizer, prefix_map
    tokenizer, prefix_map, _ = load_or_build_bpe_assets(tok_path)
    return tokenizer, prefix_map


def _decode_candidates_with_bpe_pda(
    task_id: str,
    scores_by_candidate: dict[str, float],
    tokenizer: Any,
    prefix_map: TokenPrefixMap,
    *,
    schema: str = "direct_answer",
    max_tokens: int = 36,
) -> tuple[dict[str, Any], float]:
    """Run live BPE PDAConstrainedDecoder with candidate trie filtering inside the step loop."""
    labels = list(scores_by_candidate)
    arr = np.asarray([scores_by_candidate[lbl] for lbl in labels], dtype=np.float64)
    exp_arr = np.exp(arr - np.max(arr))
    probs = exp_arr / max(float(exp_arr.sum()), 1e-12)
    prob_map = {lbl: float(prob) for lbl, prob in zip(labels, probs, strict=True)}
    cand_seqs = [
        (
            lbl,
            tokenizer.encode(
                json.dumps({"answer": lbl}, ensure_ascii=False)
                if schema == "direct_answer"
                else lbl
            ).ids,
            prob_map[lbl],
        )
        for lbl in labels
    ]
    dec_key = (id(prefix_map), schema)
    decoder = _DECODER_CACHE.get(dec_key)
    if decoder is None:
        decoder = PDAConstrainedDecoder(prefix_map, schema=schema)
        _DECODER_CACHE[dec_key] = decoder

    def score_next(gen_ids: list[int]) -> np.ndarray:
        scores = np.full(prefix_map.vocab_size, -50.0, dtype=np.float64)
        token_mass: dict[int, float] = {}
        step = len(gen_ids)
        for _, seq, prob in cand_seqs:
            if len(seq) >= step and seq[:step] == gen_ids:
                nxt = seq[step] if step < len(seq) else prefix_map.eos_id
                if nxt is not None:
                    token_mass[nxt] = token_mass.get(nxt, 0.0) + prob
        for tid, mass in token_mass.items():
            scores[tid] = math.log(max(mass, 1e-12))
        return scores

    try:
        decoded = decoder.decode_from_score_fn(
            task_id,
            score_next,
            schema=schema,
            max_tokens=max_tokens,
            allowed_token_seqs=[seq for _, seq, _ in cand_seqs],
        )
    finally:
        decoder.requests.pop(task_id, None)

    chosen = labels[int(np.argmax(probs))]
    if decoded["valid"] and isinstance(decoded["parsed"], dict):
        ans_val = decoded["parsed"].get("answer")
        if isinstance(ans_val, str) and ans_val in prob_map:
            chosen = ans_val
    return decoded, prob_map[chosen]


class WTableLanguageExpert:
    """Compiled TRAIN-only sparse table + in-context specialist using live BPE PDA decoding."""

    expert_id = "wtable-lm"
    model_version = "wtable-lm-v3"

    def __init__(
        self,
        wtable_bank: WTableBank | None = None,
        *,
        label_token_log_odds: dict[str, dict[str, float]] | None = None,
        label_priors: dict[str, float] | None = None,
        root: Path | None = None,
    ) -> None:
        self.wtable_bank = wtable_bank
        self.label_token_log_odds = label_token_log_odds or {}
        self.label_priors = label_priors or {}
        self.root = root

    @classmethod
    def fit_on_train_records(
        cls, train_records: list[dict[str, Any]], *, root: Path | None = None
    ) -> WTableLanguageExpert:
        """Compile TRAIN-only sparse language table and Naïve-Bayes/PMI log-odds."""
        vocab: dict[str, int] = {"<pad>": 0, "<unk>": 1}
        sequences: list[list[int]] = []
        label_word_counts: dict[str, Counter[str]] = defaultdict(Counter)
        label_doc_counts: Counter[str] = Counter()
        all_words: set[str] = set()

        for rec in train_records:
            words = _tokenize_words(str(rec.get("prompt", "")))
            for word in words:
                if word not in vocab:
                    vocab[word] = len(vocab)
            ans = rec.get("answer")
            if rec.get("category") == "language_classification" and isinstance(ans, str):
                label_doc_counts[ans] += 1
                label_word_counts[ans].update(words)
                all_words.update(words)
            seq = [vocab[w] for w in words]
            if isinstance(ans, str):
                for aw in _tokenize_words(ans):
                    if aw not in vocab:
                        vocab[aw] = len(vocab)
                    seq.append(vocab[aw])
            if seq:
                sequences.append(seq)

        pieces = [""] * len(vocab)
        for word, idx in vocab.items():
            pieces[idx] = word
        bank = compile_wtable_from_token_sequences(
            sequences or [[0]],
            vocab_size=len(vocab),
            vocab_pieces=pieces,
            split="train",
            top_k=8,
            num_buckets=512,
        )
        bank.metadata["word_to_id"] = vocab

        total_docs = max(1, sum(label_doc_counts.values()))
        vocab_n = max(1, len(all_words))
        log_odds: dict[str, dict[str, float]] = {}
        priors: dict[str, float] = {}
        for label, counts in label_word_counts.items():
            priors[label] = math.log((label_doc_counts[label] + 0.5) / (total_docs + 1.0))
            denom = sum(counts.values()) + vocab_n
            log_odds[label] = {
                word: math.log((counts[word] + 1.0) / denom) for word in all_words
            }
            log_odds[label]["__unk__"] = math.log(1.0 / denom)
        return cls(bank, label_token_log_odds=log_odds, label_priors=priors, root=root)

    @staticmethod
    def _extract_story_question_options(prompt: str) -> tuple[str, str, list[str]] | None:
        match = re.search(
            r"Story:\s*(.+?)\s*Question:\s*(.+?)\s*Options:\s*(.+)$",
            prompt.strip(),
            flags=re.IGNORECASE | re.DOTALL,
        )
        if not match:
            return None
        story = match.group(1).strip()
        question = match.group(2).strip()
        opts = [opt.strip().rstrip(".") for opt in match.group(3).split(",") if opt.strip()]
        if len(opts) < 2:
            return None
        return story, question, opts

    def _score_story_in_context(
        self, story: str, question: str, options: list[str]
    ) -> dict[str, float]:
        """Score options via real WTableBank n-gram/skip-gram/PMI/in-context channels."""
        sentences = [s.strip() for s in re.split(r"[.!?]+", story) if s.strip()]
        base_vocab = (
            dict(self.wtable_bank.metadata.get("word_to_id", {}))
            if self.wtable_bank is not None
            else {}
        )
        vocab: dict[str, int] = dict(base_vocab)
        vocab.setdefault("<pad>", 0)
        vocab.setdefault("<unk>", 1)

        all_words = _tokenize_words(f"{story} {question} {' '.join(options)}")
        for w in all_words:
            if w not in vocab:
                vocab[w] = len(vocab)

        sent_seqs: list[list[int]] = []
        for sent in sentences:
            ids = [vocab[w] for w in _tokenize_words(sent) if w in vocab]
            if ids:
                sent_seqs.append(ids)
        seqs: list[list[int]] = []
        for s_ids in sent_seqs:
            seqs.append(s_ids)
            seqs.append(list(reversed(s_ids)))
        story_flat = [wid for s_ids in sent_seqs for wid in s_ids]
        story_counts = Counter(story_flat)

        story_bank = compile_wtable_from_token_sequences(
            seqs or [[0]],
            vocab_size=len(vocab),
            split="train",
            top_k=min(16, max(4, len(vocab))),
            num_buckets=256,
        )

        # Channel weights emphasizing window PMI, n-gram/skip-gram, and in-context channels
        ch_weights = np.zeros(18, dtype=np.float64)
        ch_weights[1:8] = 1.5
        ch_weights[10] = 4.0
        ch_weights[11] = 2.0
        ch_weights[15] = 2.0
        ch_weights[16] = 2.5

        opt_ids = {opt: vocab[opt.lower()] for opt in options if opt.lower() in vocab}
        opt_scores: dict[str, float] = {opt: 0.0 for opt in options}
        q_words = _tokenize_words(question)

        for qw in q_words:
            qid = vocab.get(qw)
            if qid is None:
                continue
            cnt = story_counts.get(qid, 0)
            if cnt == 0:
                continue
            anchor_weight = 1.0 if cnt == 1 else (0.15 / float(cnt))
            ctx = story_flat + [qid]
            c_ids, c_sc = story_bank.query_top_k_batch([ctx])
            last_ids, last_sc = c_ids[0, -1], c_sc[0, -1]
            for ch_idx in range(18):
                w = float(ch_weights[ch_idx])
                if w <= 0.0:
                    continue
                probs = np.exp(np.clip(last_sc[ch_idx], -20.0, 0.0))
                denom = float(probs.sum())
                if denom <= 1e-12:
                    continue
                probs = probs / denom
                for tid, prob in zip(last_ids[ch_idx], probs, strict=True):
                    tid_i = int(tid)
                    for opt, oid in opt_ids.items():
                        if tid_i == oid:
                            opt_scores[opt] += anchor_weight * w * float(prob)

            # Also consult compiled TRAIN WTableBank if word IDs came from TRAIN vocabulary
            if self.wtable_bank is not None and qid < self.wtable_bank.vocab_size:
                t_ctx = [tid for tid in ctx if tid < self.wtable_bank.vocab_size]
                if t_ctx:
                    dist = self.wtable_bank.predict_distribution(t_ctx)
                    for opt, oid in opt_ids.items():
                        if oid < self.wtable_bank.vocab_size and oid in dist:
                            opt_scores[opt] += 0.05 * anchor_weight * float(dist[oid])

        return opt_scores

    def _score_sentiment_scores(self, prompt: str) -> dict[str, float] | None:
        if not self.label_token_log_odds:
            return None
        words = _tokenize_words(prompt)
        scores: dict[str, float] = {}
        for label, table in self.label_token_log_odds.items():
            total = self.label_priors.get(label, 0.0)
            unk = table.get("__unk__", -8.0)
            for w in words:
                total += table.get(w, unk)
            scores[label] = total
        return scores

    def answer(self, task_id: str, prompt: str) -> ExpertResult:
        started = time.perf_counter()
        if _is_structured_modality_payload(prompt):
            return _not_applicable_result(
                task_id,
                self.expert_id,
                self.model_version,
                "structured modality JSON payload belongs to Stage 3 perception/graph specialists",
                started,
            )
        if infer_formal_spec(prompt) is not None:
            return ExpertResult(
                schema_version="1.0",
                task_id=task_id,
                expert_id=self.expert_id,
                model_version=self.model_version,
                answer=None,
                evidence=[
                    EvidenceRef(
                        "not_applicable",
                        task_id,
                        {"reason": "exact formal tasks belong to symbolic specialist"},
                    )
                ],
                latency_ms=(time.perf_counter() - started) * 1000.0,
                status="not_applicable",
                metadata={"active_parameters": 0},
            )

        story_parsed = self._extract_story_question_options(prompt)
        if story_parsed is not None:
            story, question, opts = story_parsed
            cand_scores = self._score_story_in_context(story, question, opts)
            mode = "wtable_in_context_channels"
        elif "?" in prompt:
            return ExpertResult(
                schema_version="1.0",
                task_id=task_id,
                expert_id=self.expert_id,
                model_version=self.model_version,
                answer=None,
                evidence=[
                    EvidenceRef(
                        "not_applicable",
                        task_id,
                        {"reason": "wtable-lm does not answer open natural-language questions"},
                    )
                ],
                latency_ms=(time.perf_counter() - started) * 1000.0,
                status="not_applicable",
                metadata={"active_parameters": 0},
            )
        else:
            cand_scores = self._score_sentiment_scores(prompt)
            if cand_scores is None:
                return ExpertResult(
                    schema_version="1.0",
                    task_id=task_id,
                    expert_id=self.expert_id,
                    model_version=self.model_version,
                    answer=None,
                    evidence=[
                        EvidenceRef(
                            "not_applicable",
                            task_id,
                            {"reason": "wtable-lm not compiled for this prompt domain"},
                        )
                    ],
                    latency_ms=(time.perf_counter() - started) * 1000.0,
                    status="not_applicable",
                    metadata={"active_parameters": 0},
                )
            mode = "compiled_train_tables"

        bpe_tok, prefix_map = _resolve_bpe_assets(self.root)
        decoded, conf = _decode_candidates_with_bpe_pda(
            task_id, cand_scores, bpe_tok, prefix_map, schema="direct_answer", max_tokens=36
        )
        ans = (
            decoded["parsed"]["answer"]
            if decoded["valid"] and isinstance(decoded["parsed"], dict)
            else max(cand_scores, key=lambda k: cand_scores[k])
        )
        return ExpertResult(
            schema_version="1.0",
            task_id=task_id,
            expert_id=self.expert_id,
            model_version=self.model_version,
            answer=ans,
            raw_score=conf,
            raw_confidence=conf,
            evidence=[
                EvidenceRef(
                    "wtable_pda_decode",
                    task_id,
                    {"mode": mode, "pda_valid": decoded["valid"], "json": decoded["text"]},
                )
            ],
            latency_ms=(time.perf_counter() - started) * 1000.0,
            metadata={
                "mode": mode,
                "pda_valid": decoded["valid"],
                "pda_backend": "bpe-8192-v1",
                "active_parameters": 0,
            },
        )


def _model_precision(model: Any) -> str:
    cfg = getattr(model, "config", None)
    if isinstance(cfg, dict):
        return str(cfg.get("precision", "fp32"))
    return "fp32"


def _autocast_if_cuda(device: Any, precision: str):
    from contextlib import nullcontext

    import torch

    if getattr(device, "type", "cpu") != "cuda" or precision not in {"fp16", "bf16"}:
        return nullcontext()
    dtype = torch.float16 if precision == "fp16" else torch.bfloat16
    return torch.amp.autocast(device_type="cuda", dtype=dtype)


class PDANeuralSequenceExpert:
    """First-class neural ExpertAdapter using live BPE PDA-constrained decoding."""

    def __init__(
        self,
        expert_id: str,
        model_version: str,
        *,
        model: Any = None,
        tokenizer: Any = None,
        prefix_map: TokenPrefixMap | None = None,
        label_vocab: dict[str, dict[str, float]] | None = None,
        prompt_suffix: str = "",
    ) -> None:
        self.expert_id = expert_id
        self.model_version = model_version
        self.model = model
        self.tokenizer = tokenizer
        if prefix_map is None and tokenizer is not None:
            _, prefix_map = _resolve_bpe_assets()
        self.prefix_map = prefix_map
        self.label_vocab = label_vocab
        self.prompt_suffix = prompt_suffix
        self._pda_decoder = (
            PDAConstrainedDecoder(prefix_map, schema="direct_answer")
            if prefix_map is not None
            else None
        )

    def _active_parameters(self) -> int:
        if self.model is not None and hasattr(self.model, "parameter_count"):
            return int(self.model.parameter_count())
        return 0

    def _candidate_pool(self, prompt: str) -> list[Any]:
        story_match = re.search(r"Options:\s*(.+)$", prompt.strip(), flags=re.IGNORECASE)
        if story_match:
            opts = [o.strip().rstrip(".") for o in story_match.group(1).split(",") if o.strip()]
            if opts:
                return opts
        if infer_formal_spec(prompt) is None and "?" not in prompt:
            return ["positive", "negative"]
        return []

    def answer(self, task_id: str, prompt: str) -> ExpertResult:
        started = time.perf_counter()
        if _is_structured_modality_payload(prompt):
            return _not_applicable_result(
                task_id,
                self.expert_id,
                self.model_version,
                "structured modality JSON payload belongs to Stage 3 perception/graph specialists",
                started,
            )
        if self.model is None or self.tokenizer is None:
            return ExpertResult(
                schema_version="1.0",
                task_id=task_id,
                expert_id=self.expert_id,
                model_version=self.model_version,
                answer=None,
                evidence=[
                    EvidenceRef(
                        "not_applicable",
                        task_id,
                        {"reason": f"checkpoint for {self.expert_id} not loaded"},
                    )
                ],
                latency_ms=(time.perf_counter() - started) * 1000.0,
                status="not_applicable",
                metadata={"active_parameters": 0},
            )

        import torch

        prefix_map = self.prefix_map or _resolve_bpe_assets()[1]
        decoder = self._pda_decoder or PDAConstrainedDecoder(prefix_map, schema="direct_answer")
        self._pda_decoder = decoder

        formatted_prompt = (
            prompt.rstrip() + self.prompt_suffix if self.prompt_suffix else prompt
        )
        prompt_ids = self.tokenizer.encode(formatted_prompt).ids
        max_ctx = int(getattr(self.model, "context_length", 128))
        device = next(self.model.parameters()).device
        precision = _model_precision(self.model)

        candidates = self._candidate_pool(prompt)
        allowed_seqs = (
            [
                self.tokenizer.encode(json.dumps({"answer": cand}, ensure_ascii=False)).ids
                for cand in candidates
            ]
            if candidates
            else None
        )

        self.model.eval()

        def score_next(gen_ids: list[int]) -> np.ndarray:
            ctx = (prompt_ids + gen_ids)[-max_ctx:]
            tensor = torch.tensor([ctx], dtype=torch.long, device=device)
            with torch.no_grad(), _autocast_if_cuda(device, precision):
                if hasattr(self.model, "forward_next_logits"):
                    logits = self.model.forward_next_logits(tensor)[0].float().cpu().numpy()
                else:
                    logits = self.model(tensor)[0, -1, :].float().cpu().numpy()
            return logits

        try:
            decoded = decoder.decode_from_score_fn(
                task_id,
                score_next,
                schema="direct_answer",
                max_tokens=36,
                allowed_token_seqs=allowed_seqs,
            )
        finally:
            decoder.requests.pop(task_id, None)

        if decoded["valid"] and isinstance(decoded["parsed"], dict):
            ans = decoded["parsed"].get("answer")
            conf = float(decoded["confidence"])
            return ExpertResult(
                schema_version="1.0",
                task_id=task_id,
                expert_id=self.expert_id,
                model_version=self.model_version,
                answer=ans,
                raw_score=conf,
                raw_confidence=conf,
                evidence=[
                    EvidenceRef(
                        "neural_pda_decode",
                        task_id,
                        {
                            "pda_valid": True,
                            "pda_backend": "bpe-8192-v1",
                            "json": decoded["text"],
                            "active_parameters": self._active_parameters(),
                        },
                    )
                ],
                latency_ms=(time.perf_counter() - started) * 1000.0,
                metadata={
                    "pda_valid": True,
                    "pda_backend": "bpe-8192-v1",
                    "candidate_filtered": bool(candidates),
                    "active_parameters": self._active_parameters(),
                },
            )

        return ExpertResult(
            schema_version="1.0",
            task_id=task_id,
            expert_id=self.expert_id,
            model_version=self.model_version,
            answer=None,
            evidence=[
                EvidenceRef("pda_incomplete", task_id, {"reason": "no valid PDA termination"})
            ],
            latency_ms=(time.perf_counter() - started) * 1000.0,
            status="abstain",
            metadata={"active_parameters": self._active_parameters()},
        )


class NeuroSymbolicFormalizerExpert:
    """Neural SFT word-problem formalizer (live BPE PDA -> SymPy/Z3) with CPU test fallback."""

    expert_id = "neuro-symbolic"

    def __init__(
        self,
        op_weights: dict[str, dict[str, float]] | None = None,
        *,
        model: Any = None,
        tokenizer: Any = None,
        prefix_map: TokenPrefixMap | None = None,
        prompt_suffix: str = "\n",
        model_version: str | None = None,
    ) -> None:
        self.op_weights = op_weights or {}
        self.model = model
        self.tokenizer = tokenizer
        if prefix_map is None and tokenizer is not None:
            _, prefix_map = _resolve_bpe_assets()
        self.prefix_map = prefix_map
        self.prompt_suffix = prompt_suffix
        self.model_version = model_version or (
            "neuro-symbolic-v3" if model is not None else "heuristic-formalizer-cpu-fixture"
        )
        self._pda_decoder = (
            PDAConstrainedDecoder(self.prefix_map, schema="formalizer")
            if self.prefix_map is not None
            else None
        )

    def _active_parameters(self) -> int:
        if self.model is not None and hasattr(self.model, "parameter_count"):
            return int(self.model.parameter_count())
        return len(self.op_weights)

    @classmethod
    def fit_on_train_records(
        cls,
        train_records: list[dict[str, Any]],
        *,
        model: Any = None,
        tokenizer: Any = None,
        prefix_map: TokenPrefixMap | None = None,
        prompt_suffix: str = "\n",
    ) -> NeuroSymbolicFormalizerExpert:
        """Bind a neural SFT formalizer when available, or fit CPU-fixture fallback."""
        if model is not None and tokenizer is not None:
            return cls(
                op_weights={},
                model=model,
                tokenizer=tokenizer,
                prefix_map=prefix_map,
                prompt_suffix=prompt_suffix,
                model_version="neuro-symbolic-v3",
            )
        op_counts: Counter[str] = Counter()
        word_counts: dict[str, Counter[str]] = defaultdict(Counter)
        vocab: set[str] = set()
        for rec in train_records:
            target = rec.get("formal_target")
            if not isinstance(target, dict) or "op" not in target:
                continue
            op = str(target["op"])
            words = _tokenize_words(str(rec.get("prompt", "")))
            op_counts[op] += 1
            word_counts[op].update(words)
            vocab.update(words)

        total_docs = max(1, sum(op_counts.values()))
        weights: dict[str, dict[str, float]] = {}
        for op, counts in word_counts.items():
            denom = sum(counts.values()) + max(1, len(vocab))
            table = {w: math.log((counts[w] + 1.0) / denom) for w in vocab}
            table["__prior__"] = math.log((op_counts[op] + 0.5) / (total_docs + 1.0))
            table["__unk__"] = math.log(1.0 / denom)
            weights[op] = table
        return cls(op_weights=weights, model_version="heuristic-formalizer-cpu-fixture")

    def _predict_op(self, prompt: str) -> tuple[str, float] | None:
        if not self.op_weights:
            return None
        words = _tokenize_words(prompt)
        scores: dict[str, float] = {}
        for op, table in self.op_weights.items():
            score = table.get("__prior__", 0.0)
            unk = table.get("__unk__", -8.0)
            for w in words:
                score += table.get(w, unk)
            scores[op] = score
        ops = list(scores)
        arr = np.asarray([scores[o] for o in ops], dtype=np.float64)
        exp_arr = np.exp(arr - np.max(arr))
        probs = exp_arr / max(float(exp_arr.sum()), 1e-12)
        best_idx = int(np.argmax(probs))
        return ops[best_idx], float(probs[best_idx])

    @staticmethod
    def _formalize_prompt(prompt: str, op: str) -> str | None:
        lower = prompt.lower()
        if op == "date_arithmetic":
            date_m = re.search(r"(\d{4}-\d{2}-\d{2})", prompt)
            if not date_m:
                return None
            date_str = date_m.group(1)
            rem_prompt = prompt.replace(date_str, " ", 1)
            day_nums = [int(n) for n in re.findall(r"\b(\d+)\b", rem_prompt)]
            if not day_nums:
                return None
            sign = "-" if any(w in lower for w in ("before", "ago", "earlier", "subtract")) else "+"
            return f"{date_str} {sign} {day_nums[0]} days"

        if op == "unit_conversion":
            nums = re.findall(r"\b(\d+(?:\.\d+)?)\b", prompt)
            unit_aliases = {
                "kilometer": "km",
                "kilometers": "km",
                "km": "km",
                "meter": "m",
                "meters": "m",
                "m": "m",
                "centimeter": "cm",
                "centimeters": "cm",
                "cm": "cm",
                "kilogram": "kg",
                "kilograms": "kg",
                "kg": "kg",
                "gram": "g",
                "grams": "g",
                "g": "g",
                "hour": "h",
                "hours": "h",
                "h": "h",
                "minute": "min",
                "minutes": "min",
                "min": "min",
                "second": "s",
                "seconds": "s",
                "s": "s",
            }
            found_units: list[str] = []
            for tok in re.findall(r"[a-z]+", lower):
                if tok in unit_aliases:
                    canonical = unit_aliases[tok]
                    if not found_units or found_units[-1] != canonical:
                        found_units.append(canonical)
            if nums and len(found_units) >= 2:
                return f"convert {nums[0]} {found_units[0]} to {found_units[1]}"
            return None

        nums = [int(n) for n in re.findall(r"-?\d+", prompt)]
        if op == "linear_equations" and len(nums) >= 3:
            a, b, c = nums[0], nums[1], nums[2]
            if any(w in lower for w in ("minus", "less", "subtract", "decreas")):
                b = -abs(b)
            return f"{a}*x {b:+d} = {c}"

        if op == "arithmetic" and len(nums) >= 2:
            if len(nums) >= 3 and any(
                w in lower for w in ("packs", "boxes", "crates", "each", "times", "rows")
            ):
                if any(w in lower for w in ("gave", "give", "left", "remove", "spent", "lost")):
                    return f"{nums[0]} * {nums[1]} - {nums[2]}"
                return f"{nums[0]} * {nums[1]} + {nums[2]}"
            if any(w in lower for w in ("times", "product", "multiplied", "each")):
                return f"{nums[0]} * {nums[1]}"
            if any(w in lower for w in ("gave", "remaining", "minus", "difference", "subtract")):
                return f"{nums[0]} - {nums[1]}"
            return f"{nums[0]} + {nums[1]}"
        return None

    def answer(self, task_id: str, prompt: str) -> ExpertResult:
        started = time.perf_counter()
        if _is_structured_modality_payload(prompt):
            return _not_applicable_result(
                task_id,
                self.expert_id,
                self.model_version,
                "structured modality JSON payload belongs to Stage 3 perception/graph specialists",
                started,
            )
        if infer_formal_spec(prompt) is not None or "?" not in prompt:
            return ExpertResult(
                schema_version="1.0",
                task_id=task_id,
                expert_id=self.expert_id,
                model_version=self.model_version,
                answer=None,
                evidence=[
                    EvidenceRef(
                        "not_applicable",
                        task_id,
                        {"reason": "prompt is not a prose word problem"},
                    )
                ],
                latency_ms=(time.perf_counter() - started) * 1000.0,
                status="not_applicable",
                metadata={"active_parameters": 0},
            )
        # Skip story comprehension passages ("Story: ... Options: ...")
        if "Story:" in prompt and "Options:" in prompt:
            return ExpertResult(
                schema_version="1.0",
                task_id=task_id,
                expert_id=self.expert_id,
                model_version=self.model_version,
                answer=None,
                evidence=[
                    EvidenceRef(
                        "not_applicable",
                        task_id,
                        {"reason": "story recall requires sequence/table memory"},
                    )
                ],
                latency_ms=(time.perf_counter() - started) * 1000.0,
                status="not_applicable",
                metadata={"active_parameters": 0},
            )

        if self.model is not None and self.tokenizer is not None:
            import torch

            from hai.verification.layer import verify_inference_result

            prefix_map = self.prefix_map or _resolve_bpe_assets()[1]
            decoder = self._pda_decoder or PDAConstrainedDecoder(prefix_map, schema="formalizer")
            self._pda_decoder = decoder
            formatted_prompt = (
                prompt.rstrip() + self.prompt_suffix if self.prompt_suffix else prompt
            )
            prompt_ids = self.tokenizer.encode(formatted_prompt).ids
            max_ctx = int(getattr(self.model, "context_length", 128))
            device = next(self.model.parameters()).device
            precision = _model_precision(self.model)
            self.model.eval()

            def score_next(gen_ids: list[int]) -> np.ndarray:
                ctx = (prompt_ids + gen_ids)[-max_ctx:]
                tensor = torch.tensor([ctx], dtype=torch.long, device=device)
                with torch.no_grad(), _autocast_if_cuda(device, precision):
                    if hasattr(self.model, "forward_next_logits"):
                        logits = self.model.forward_next_logits(tensor)[0].float().cpu().numpy()
                    else:
                        logits = self.model(tensor)[0, -1, :].float().cpu().numpy()
                return logits

            grounded_nums = frozenset(re.findall(r"\d+(?:\.\d+)?", prompt))
            try:
                decoded = decoder.decode_from_score_fn(
                    task_id,
                    score_next,
                    schema="formalizer",
                    max_tokens=64,
                    grounded_numbers=grounded_nums,
                )
            finally:
                decoder.requests.pop(task_id, None)

            if not decoded["valid"] or not isinstance(decoded["parsed"], dict):
                return ExpertResult(
                    schema_version="1.0",
                    task_id=task_id,
                    expert_id=self.expert_id,
                    model_version=self.model_version,
                    answer=None,
                    evidence=[
                        EvidenceRef(
                            "pda_incomplete",
                            task_id,
                            {"text": decoded["text"], "final_phase": decoded["final_phase"]},
                        )
                    ],
                    latency_ms=(time.perf_counter() - started) * 1000.0,
                    status="abstain",
                    metadata={
                        "active_parameters": self._active_parameters(),
                        "formalization_mode": "neural_sft_bpe_pda",
                    },
                )

            op = str(decoded["parsed"].get("op", ""))
            formal_expr = str(decoded["parsed"].get("formal_expr", ""))
            conf = float(decoded["confidence"])
            formalization_mode = "neural_sft_bpe_pda"
        else:
            # Explicit CPU unit-test fallback only (rejected whenever require_real_checkpoints=True)
            predicted = self._predict_op(prompt)
            if predicted is None:
                return ExpertResult(
                    schema_version="1.0",
                    task_id=task_id,
                    expert_id=self.expert_id,
                    model_version=self.model_version,
                    answer=None,
                    evidence=[
                        EvidenceRef("not_applicable", task_id, {"reason": "formalizer not fitted"})
                    ],
                    latency_ms=(time.perf_counter() - started) * 1000.0,
                    status="not_applicable",
                    metadata={"active_parameters": 0},
                )
            op, conf = predicted
            formal_expr = self._formalize_prompt(prompt, op) or ""
            if not formal_expr:
                return ExpertResult(
                    schema_version="1.0",
                    task_id=task_id,
                    expert_id=self.expert_id,
                    model_version=self.model_version,
                    answer=None,
                    evidence=[
                        EvidenceRef("formalization_failed", task_id, {"predicted_op": op})
                    ],
                    latency_ms=(time.perf_counter() - started) * 1000.0,
                    status="abstain",
                    metadata={"active_parameters": 0, "predicted_op": op},
                )
            bpe_tok, prefix_map = _resolve_bpe_assets()
            spec_payload = {"op": op, "formal_expr": formal_expr}
            spec_str = json.dumps(spec_payload, ensure_ascii=False)
            decoded, _ = _decode_candidates_with_bpe_pda(
                task_id,
                {spec_str: 1.0},
                bpe_tok,
                prefix_map,
                schema="formalizer",
                max_tokens=64,
            )
            if not decoded["valid"]:
                return ExpertResult(
                    schema_version="1.0",
                    task_id=task_id,
                    expert_id=self.expert_id,
                    model_version=self.model_version,
                    answer=None,
                    evidence=[EvidenceRef("pda_rejected", task_id, {"spec": spec_payload})],
                    latency_ms=(time.perf_counter() - started) * 1000.0,
                    status="error",
                    metadata={"active_parameters": 0},
                )
            formalization_mode = "heuristic_cpu_fixture"

        try:
            sym_res = execute_formal_spec(op, formal_expr)
        except SymbolicError as exc:
            return ExpertResult(
                schema_version="1.0",
                task_id=task_id,
                expert_id=self.expert_id,
                model_version=self.model_version,
                answer=None,
                evidence=[EvidenceRef("error", task_id, {"message": str(exc)})],
                latency_ms=(time.perf_counter() - started) * 1000.0,
                status="error",
                metadata={
                    "active_parameters": self._active_parameters(),
                    "formal_op": op,
                    "formal_expr": formal_expr,
                    "formalization_mode": formalization_mode,
                },
            )

        candidate = ExpertResult(
            schema_version="1.0",
            task_id=task_id,
            expert_id=self.expert_id,
            model_version=self.model_version,
            answer=sym_res.value,
            raw_score=conf,
            raw_confidence=conf,
            evidence=[
                EvidenceRef(
                    "neuro_symbolic_formalization",
                    task_id,
                    {
                        "op": op,
                        "formal_expr": formal_expr,
                        "trace": sym_res.trace,
                        "mode": formalization_mode,
                    },
                )
            ],
            latency_ms=(time.perf_counter() - started) * 1000.0,
            metadata={
                "formal_op": op,
                "formal_expr": formal_expr,
                "pda_json": decoded["text"],
                "pda_backend": "bpe-8192-v1",
                "formalization_mode": formalization_mode,
                "active_parameters": self._active_parameters(),
            },
        )
        from hai.verification.layer import verify_inference_result

        chk = verify_inference_result(prompt, candidate)
        if chk.status == "rejected":
            return ExpertResult(
                schema_version="1.0",
                task_id=task_id,
                expert_id=self.expert_id,
                model_version=self.model_version,
                answer=None,
                evidence=[
                    EvidenceRef(
                        "verification_rejected",
                        task_id,
                        {"reason": chk.reason, "op": op, "formal_expr": formal_expr},
                    )
                ],
                latency_ms=(time.perf_counter() - started) * 1000.0,
                status="error",
                metadata={
                    "formal_op": op,
                    "formal_expr": formal_expr,
                    "formalization_mode": formalization_mode,
                    "active_parameters": self._active_parameters(),
                },
            )
        return ExpertResult(
            schema_version="1.0",
            task_id=task_id,
            expert_id=self.expert_id,
            model_version=self.model_version,
            answer=candidate.answer,
            raw_score=conf,
            raw_confidence=conf,
            evidence=candidate.evidence,
            verified=chk.passed,
            verification_type=chk.strength if chk.passed else None,
            latency_ms=(time.perf_counter() - started) * 1000.0,
            metadata=candidate.metadata,
        )


def _discover_neural_experts(
    root: Path, *, benchmark_version: int = 3
) -> dict[str, tuple[Any, Any, TokenPrefixMap, str]]:
    """Auto-load SHA-256 verified scratch neural checkpoints under `root` when present."""
    tok_path = (root / _TOKENIZER_REL).resolve()
    if not tok_path.is_file():
        return {}
    try:
        import torch

        from hai.common.checkpoints import verify_and_load_checkpoint
        from hai.data.pipeline import sha256_file
        from hai.models.hybrid_core import (
            HybridSequenceModel,
            _resolve_wtable_bank,
            load_hybrid_config,
        )
    except ImportError:
        return {}

    tokenizer, prefix_map = _resolve_bpe_assets(root)
    vocab_size = len(json.loads(tok_path.read_text(encoding="utf-8"))["model"]["vocab"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if benchmark_version >= 3:
        specs: tuple[tuple[str, str, tuple[str, ...]], ...] = (
            (
                "transformer-mla",
                "configs/models/transformer-mla.yaml",
                ("TMLA-0001-SFT-V3", "TMLA-0001-SFT", "TMLA-0001"),
            ),
            (
                "mamba2-ssd",
                "configs/models/mamba2-ssd.yaml",
                ("MSSD-0001-SFT-V3", "MSSD-0001-SFT", "MSSD-0001"),
            ),
            (
                "hybrid-8-1",
                "configs/models/hybrid-8-1.yaml",
                ("HYBR-0001-SFT-V3", "HYBR-0001-SFT", "HYBR-0001"),
            ),
            (
                "neuro-symbolic",
                "configs/models/hybrid-8-1.yaml",
                ("HYBR-0001-FORMAL-SFT",),
            ),
        )
    else:
        specs = (
            (
                "transformer-mla",
                "configs/models/transformer-mla.yaml",
                ("TMLA-0001-SFT", "TMLA-0001"),
            ),
            ("mamba2-ssd", "configs/models/mamba2-ssd.yaml", ("MSSD-0001-SFT", "MSSD-0001")),
            ("hybrid-8-1", "configs/models/hybrid-8-1.yaml", ("HYBR-0001-SFT", "HYBR-0001")),
        )

    loaded: dict[str, tuple[Any, Any, TokenPrefixMap, str]] = {}
    for eid, cfg_rel, candidates in specs:
        cfg_path = root / cfg_rel
        if not cfg_path.is_file():
            continue
        ckpt_path: Path | None = None
        for exp_name in candidates:
            candidate = root / "artifacts" / "checkpoints" / exp_name / "checkpoint.pt"
            if candidate.is_file():
                ckpt_path = candidate
                break
        if ckpt_path is None:
            continue
        ckpt = verify_and_load_checkpoint(ckpt_path, map_location=device)
        ckpt_sha = sha256_file(ckpt_path)
        cache_key = (eid, ckpt_sha)
        if cache_key in _LOADED_NEURAL_CACHE:
            loaded[eid] = _LOADED_NEURAL_CACHE[cache_key]
            continue

        config = load_hybrid_config(cfg_path)
        config["vocab_size"] = vocab_size
        bank = _resolve_wtable_bank(config, root)
        model = HybridSequenceModel(config, wtable_bank=bank).to(device)
        model.load_state_dict(ckpt["model"])
        model.eval()
        prompt_suffix = ""
        meta_path = ckpt_path.parent / "metadata.json"
        if meta_path.is_file():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                if meta.get("sft_prompt_newline"):
                    prompt_suffix = "\n"
            except json.JSONDecodeError:
                pass
        entry = (model, tokenizer, prefix_map, prompt_suffix)
        _LOADED_NEURAL_CACHE[cache_key] = entry
        loaded[eid] = entry
    return loaded


def _infer_benchmark_version(train_records: list[dict[str, Any]] | None) -> int:
    if not train_records:
        return 3
    first_id = str(train_records[0].get("id", ""))
    if first_id.startswith("core-objective-v2:"):
        return 2
    if first_id.startswith("core-objective-v1:"):
        return 1
    return 3


def core_experts(
    *,
    train_records: list[dict[str, Any]] | None = None,
    neural_models: dict[str, tuple[Any, Any]] | None = None,
    root: Path | None = None,
    require_real_checkpoints: bool = False,
) -> dict[str, ExpertAdapter]:
    """Build the core heterogeneous expert pool without NotApplicableExpert stubs."""
    wtable_expert = (
        WTableLanguageExpert.fit_on_train_records(train_records, root=root)
        if train_records
        else WTableLanguageExpert(root=root)
    )
    bench_ver = _infer_benchmark_version(train_records)
    discovered = (
        _discover_neural_experts(root, benchmark_version=bench_ver)
        if (neural_models is None and root is not None)
        else {}
    )

    if neural_models is not None and "neuro-symbolic" in neural_models:
        ns_model, ns_tok = neural_models["neuro-symbolic"]
        formalizer_expert = NeuroSymbolicFormalizerExpert.fit_on_train_records(
            train_records or [],
            model=ns_model,
            tokenizer=ns_tok,
            prompt_suffix="\n",
        )
    elif "neuro-symbolic" in discovered:
        ns_model, ns_tok, ns_pmap, ns_suffix = discovered["neuro-symbolic"]
        formalizer_expert = NeuroSymbolicFormalizerExpert.fit_on_train_records(
            train_records or [],
            model=ns_model,
            tokenizer=ns_tok,
            prefix_map=ns_pmap,
            prompt_suffix=ns_suffix or "\n",
        )
    else:
        formalizer_expert = (
            NeuroSymbolicFormalizerExpert.fit_on_train_records(train_records)
            if train_records
            else NeuroSymbolicFormalizerExpert()
        )

    pool: dict[str, ExpertAdapter] = {
        "symbolic": SymbolicExpert(),
        "wtable-lm": wtable_expert,
        "neuro-symbolic": formalizer_expert,
    }
    version_tag = "v3" if bench_ver >= 3 else "v2"
    if neural_models is not None:
        for eid in ("transformer-mla", "mamba2-ssd", "hybrid-8-1"):
            model, tok = neural_models.get(eid, (None, None))
            pool[eid] = PDANeuralSequenceExpert(
                eid, f"{eid}-{version_tag}", model=model, tokenizer=tok
            )
    else:
        for eid in ("transformer-mla", "mamba2-ssd", "hybrid-8-1"):
            if eid in discovered:
                model, tok, prefix_map, prompt_suffix = discovered[eid]
                pool[eid] = PDANeuralSequenceExpert(
                    eid,
                    f"{eid}-{version_tag}",
                    model=model,
                    tokenizer=tok,
                    prefix_map=prefix_map,
                    prompt_suffix=prompt_suffix,
                )
            else:
                pool[eid] = PDANeuralSequenceExpert(eid, f"{eid}-{version_tag}")

    if require_real_checkpoints:
        if root is None or not (root / _TOKENIZER_REL).is_file():
            raise ValueError(
                "require_real_checkpoints=True requires canonical bpe-8192-v1 tokenizer on disk"
            )
        missing = [
            eid
            for eid in ("transformer-mla", "mamba2-ssd", "hybrid-8-1", "neuro-symbolic")
            if getattr(pool[eid], "model", None) is None
        ]
        if missing or pool["neuro-symbolic"].model_version != "neuro-symbolic-v3":
            raise ValueError(
                "require_real_checkpoints=True requires loaded real checkpoints for all "
                f"neural/formalizer experts; missing={missing}, "
                f"formalizer={pool['neuro-symbolic'].model_version!r}"
            )
    return pool


# ---------------------------------------------------------------------------
# Stage 3 Remediation (P18-v2 & P20-v2..P24-v2): Modality ExpertAdapters
# ---------------------------------------------------------------------------


def _parse_modality_payload(prompt: str, expected_modality: str) -> tuple[str, Any]:
    stripped = prompt.strip()
    if not stripped.startswith("{"):
        return "not_applicable", f"prompt is not a {expected_modality} JSON payload"
    try:
        payload = json.loads(stripped)
    except json.JSONDecodeError:
        if f'"{expected_modality}"' in stripped:
            return "error", f"malformed {expected_modality} JSON payload"
        if '"modality"' not in stripped:
            if expected_modality == "graph" and (
                '"features"' in stripped or '"adjacency"' in stripped
            ):
                return "error", "malformed graph JSON payload"
            if (
                expected_modality == "visual_qa"
                and '"image"' in stripped
                and '"question"' in stripped
            ):
                return "error", "malformed visual_qa JSON payload"
            if (
                expected_modality == "vision"
                and '"image"' in stripped
                and '"question"' not in stripped
            ):
                return "error", "malformed vision JSON payload"
            if (
                expected_modality in {"audio", "speech_asr"}
                and '"waveform"' in stripped
                and '"image"' not in stripped
                and '"features"' not in stripped
            ):
                return "error", f"malformed {expected_modality} JSON payload"
        return "not_applicable", "unparseable non-matching JSON payload"
    if not isinstance(payload, dict):
        return "not_applicable", "JSON payload must be a mapping"
    if "modality" in payload and payload["modality"] is not None:
        mod = payload["modality"]
        if mod != expected_modality:
            return "not_applicable", f"modality {mod!r} != {expected_modality!r}"
        return "ok", payload
    if expected_modality == "graph":
        if "features" in payload and "adjacency" in payload:
            return "ok", payload
        if (
            ("features" in payload or "adjacency" in payload)
            and "image" not in payload
            and "waveform" not in payload
        ):
            return "error", "graph payload requires both 'features' and 'adjacency'"
        return "not_applicable", f"untagged JSON payload incompatible with {expected_modality!r}"
    if expected_modality == "vision":
        if "image" in payload and "question" not in payload:
            return "ok", payload
        return "not_applicable", f"untagged JSON payload incompatible with {expected_modality!r}"
    if expected_modality == "visual_qa":
        if "image" in payload and "question" in payload:
            return "ok", payload
        return "not_applicable", f"untagged JSON payload incompatible with {expected_modality!r}"
    if expected_modality in {"audio", "speech_asr"}:
        if "waveform" in payload and "image" not in payload and "features" not in payload:
            return "ok", payload
        return "not_applicable", f"untagged JSON payload incompatible with {expected_modality!r}"
    return "not_applicable", f"untagged JSON payload incompatible with {expected_modality!r}"


def _not_applicable_result(
    task_id: str, expert_id: str, model_version: str, reason: str, started: float
) -> ExpertResult:
    return ExpertResult(
        schema_version="1.0",
        task_id=task_id,
        expert_id=expert_id,
        model_version=model_version,
        answer=None,
        evidence=[EvidenceRef("not_applicable", task_id, {"reason": reason})],
        latency_ms=(time.perf_counter() - started) * 1000.0,
        status="not_applicable",
        metadata={"active_parameters": 0},
    )


def _error_result(
    task_id: str,
    expert_id: str,
    model_version: str,
    reason: str,
    started: float,
    *,
    active_parameters: int = 0,
) -> ExpertResult:
    return ExpertResult(
        schema_version="1.0",
        task_id=task_id,
        expert_id=expert_id,
        model_version=model_version,
        answer=None,
        evidence=[EvidenceRef("malformed_modality_input", task_id, {"reason": reason})],
        latency_ms=(time.perf_counter() - started) * 1000.0,
        status="error",
        metadata={"active_parameters": active_parameters},
    )


def _apply_optional_calibrator(
    calibrator_artifact: dict[str, Any] | None, raw_conf: float
) -> float | None:
    if calibrator_artifact is None:
        return None
    from hai.calibration.engine import apply_calibrator_score

    val = float(apply_calibrator_score(calibrator_artifact, raw_conf))
    return min(max(val, 0.0), 1.0)


def _load_optional_calibrator(path: Path | None) -> dict[str, Any] | None:
    if path is None or not path.is_file():
        return None
    from hai.calibration.engine import load_calibrator_artifact

    return load_calibrator_artifact(path)


def _normalize_image_array(arr: np.ndarray, expected_size: int) -> np.ndarray:
    if arr.ndim != 2 or arr.shape != (expected_size, expected_size):
        raise ValueError(f"expected ({expected_size}, {expected_size}) image, got {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError("image contains non-finite values")
    f = arr.astype(np.float32)
    if float(f.max()) > 1.5:
        return (f / 255.0 - 0.5) / 0.5
    if float(f.min()) >= 0.0 and float(f.max()) <= 1.0:
        return (f - 0.5) / 0.5
    return f


class GraphNeuralExpert:
    """SHA-256-verified inductive RelationalGNN ExpertAdapter (P18-v2)."""

    expert_id = "gnn-v2"
    model_version = "gnn-v2"

    def __init__(
        self,
        *,
        model: Any = None,
        feature_dim: int = 16,
        checkpoint_sha256: str | None = None,
        calibrator: dict[str, Any] | None = None,
    ) -> None:
        self.model = model
        self.feature_dim = feature_dim
        self.checkpoint_sha256 = checkpoint_sha256
        self.calibrator = calibrator

    @classmethod
    def from_checkpoint(
        cls, checkpoint_path: Path, calibrator_path: Path | None = None
    ) -> GraphNeuralExpert:
        import torch

        from hai.common.checkpoints import verify_and_load_checkpoint
        from hai.data.pipeline import sha256_file
        from hai.models.gnn import RelationalGNN

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = verify_and_load_checkpoint(checkpoint_path, map_location=device)
        cfg = ckpt["config"]
        model = RelationalGNN(
            int(cfg["feature_dim"]),
            int(cfg["hidden_dim"]),
            int(cfg["classes"]),
            layers=int(cfg["layers"]),
        ).to(device)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        return cls(
            model=model,
            feature_dim=int(cfg["feature_dim"]),
            checkpoint_sha256=sha256_file(checkpoint_path),
            calibrator=_load_optional_calibrator(calibrator_path),
        )

    def _active_parameters(self) -> int:
        return int(self.model.parameter_count()) if self.model is not None else 0

    def predict(
        self,
        task_id: str,
        features: Any,
        adjacency: Any,
        *,
        target_node: int | None = None,
        started: float | None = None,
    ) -> ExpertResult:
        t0 = started if started is not None else time.perf_counter()
        if self.model is None:
            return _not_applicable_result(
                task_id, self.expert_id, self.model_version, "gnn-v2 checkpoint not loaded", t0
            )
        import torch

        try:
            feat_arr = np.asarray(features, dtype=np.float32)
            adj_arr = np.asarray(adjacency, dtype=np.float32)
        except (TypeError, ValueError) as exc:
            return _error_result(
                task_id, self.expert_id, self.model_version, str(exc), t0,
                active_parameters=self._active_parameters(),
            )
        if feat_arr.ndim != 2 or feat_arr.shape[1] != self.feature_dim or feat_arr.shape[0] < 1:
            return _error_result(
                task_id,
                self.expert_id,
                self.model_version,
                f"expected (N, {self.feature_dim}) features, got {feat_arr.shape}",
                t0,
                active_parameters=self._active_parameters(),
            )
        n = feat_arr.shape[0]
        if adj_arr.ndim != 2 or adj_arr.shape != (n, n):
            return _error_result(
                task_id,
                self.expert_id,
                self.model_version,
                f"expected ({n}, {n}) adjacency, got {adj_arr.shape}",
                t0,
                active_parameters=self._active_parameters(),
            )
        if not np.isfinite(feat_arr).all() or not np.isfinite(adj_arr).all():
            return _error_result(
                task_id,
                self.expert_id,
                self.model_version,
                "graph inputs contain non-finite values",
                t0,
                active_parameters=self._active_parameters(),
            )
        if target_node is not None and not (0 <= int(target_node) < n):
            return _error_result(
                task_id,
                self.expert_id,
                self.model_version,
                f"target_node {target_node} out of bounds for N={n}",
                t0,
                active_parameters=self._active_parameters(),
            )

        device = next(self.model.parameters()).device
        ft = torch.from_numpy(feat_arr).to(device)
        adj_t = torch.from_numpy(adj_arr).to(device)
        norm_adj = adj_t / adj_t.sum(dim=1, keepdim=True).clamp_min(1.0)
        with torch.no_grad():
            probs = torch.softmax(self.model(ft, norm_adj), dim=-1)
        if target_node is not None:
            idx = int(target_node)
            conf = float(probs[idx].max().cpu())
            ans = str(int(probs[idx].argmax().cpu()))
        else:
            preds = probs.argmax(dim=-1).cpu().tolist()
            conf = float(probs.max(dim=-1).values.mean().cpu())
            ans = str(preds[0]) if n == 1 else json.dumps(preds)
        cal_conf = _apply_optional_calibrator(self.calibrator, conf)
        return ExpertResult(
            schema_version="1.0",
            task_id=task_id,
            expert_id=self.expert_id,
            model_version=self.model_version,
            answer=ans,
            raw_score=conf,
            raw_confidence=conf,
            calibrated_confidence=cal_conf,
            evidence=[
                EvidenceRef(
                    "gnn_inference",
                    task_id,
                    {
                        "nodes": n,
                        "checkpoint_sha256": self.checkpoint_sha256,
                        "active_parameters": self._active_parameters(),
                    },
                )
            ],
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            metadata={
                "modality": "graph",
                "device": str(device),
                "active_parameters": self._active_parameters(),
                "checkpoint_sha256": self.checkpoint_sha256,
            },
        )

    def answer(self, task_id: str, prompt: str) -> ExpertResult:
        started = time.perf_counter()
        kind, payload = _parse_modality_payload(prompt, "graph")
        if kind == "not_applicable":
            return _not_applicable_result(
                task_id, self.expert_id, self.model_version, payload, started
            )
        if kind == "error":
            return _error_result(
                task_id, self.expert_id, self.model_version, payload, started,
                active_parameters=self._active_parameters(),
            )
        if self.model is None:
            return _not_applicable_result(
                task_id, self.expert_id, self.model_version, "gnn-v2 checkpoint not loaded", started
            )
        if "features" not in payload or "adjacency" not in payload:
            return _error_result(
                task_id,
                self.expert_id,
                self.model_version,
                "graph payload requires 'features' and 'adjacency'",
                started,
                active_parameters=self._active_parameters(),
            )
        return self.predict(
            task_id,
            payload["features"],
            payload["adjacency"],
            target_node=payload.get("target_node"),
            started=started,
        )


class VisionExpert:
    """SHA-256-verified scratch ConvStemViT ExpertAdapter (P20-v2)."""

    expert_id = "vision-v2"
    model_version = "vision-v2"

    def __init__(
        self,
        *,
        model: Any = None,
        image_size: int = 28,
        class_names: tuple[str, ...] | list[str] | None = None,
        checkpoint_sha256: str | None = None,
        calibrator: dict[str, Any] | None = None,
    ) -> None:
        from hai.data.pipeline import FASHION_MNIST_CLASSES

        self.model = model
        self.image_size = image_size
        self.class_names = tuple(class_names or FASHION_MNIST_CLASSES)
        self.checkpoint_sha256 = checkpoint_sha256
        self.calibrator = calibrator

    @classmethod
    def from_checkpoint(
        cls, checkpoint_path: Path, calibrator_path: Path | None = None
    ) -> VisionExpert:
        import torch

        from hai.common.checkpoints import verify_and_load_checkpoint
        from hai.data.pipeline import sha256_file
        from hai.models.vision import ConvStemViT

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = verify_and_load_checkpoint(checkpoint_path, map_location=device)
        cfg = ckpt["config"]
        model = ConvStemViT(cfg).to(device)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        return cls(
            model=model,
            image_size=int(cfg["image_size"]),
            checkpoint_sha256=sha256_file(checkpoint_path),
            calibrator=_load_optional_calibrator(calibrator_path),
        )

    def _active_parameters(self) -> int:
        return int(self.model.parameter_count()) if self.model is not None else 0

    def predict(self, task_id: str, image: Any, *, started: float | None = None) -> ExpertResult:
        t0 = started if started is not None else time.perf_counter()
        if self.model is None:
            return _not_applicable_result(
                task_id, self.expert_id, self.model_version, "vision-v2 checkpoint not loaded", t0
            )
        import torch

        try:
            normed = _normalize_image_array(np.asarray(image, dtype=np.float32), self.image_size)
        except (TypeError, ValueError) as exc:
            return _error_result(
                task_id, self.expert_id, self.model_version, str(exc), t0,
                active_parameters=self._active_parameters(),
            )
        device = next(self.model.parameters()).device
        tensor = torch.from_numpy(normed).unsqueeze(0).unsqueeze(0).to(device)
        with torch.no_grad():
            probs = torch.softmax(self.model(tensor), dim=-1)[0]
        conf = float(probs.max().cpu())
        pred_id = int(probs.argmax().cpu())
        ans = self.class_names[pred_id] if pred_id < len(self.class_names) else str(pred_id)
        cal_conf = _apply_optional_calibrator(self.calibrator, conf)
        return ExpertResult(
            schema_version="1.0",
            task_id=task_id,
            expert_id=self.expert_id,
            model_version=self.model_version,
            answer=ans,
            raw_score=conf,
            raw_confidence=conf,
            calibrated_confidence=cal_conf,
            evidence=[
                EvidenceRef(
                    "vision_classification",
                    task_id,
                    {
                        "pred_id": pred_id,
                        "checkpoint_sha256": self.checkpoint_sha256,
                        "active_parameters": self._active_parameters(),
                    },
                )
            ],
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            metadata={
                "modality": "vision",
                "device": str(device),
                "active_parameters": self._active_parameters(),
                "checkpoint_sha256": self.checkpoint_sha256,
            },
        )

    def answer(self, task_id: str, prompt: str) -> ExpertResult:
        started = time.perf_counter()
        kind, payload = _parse_modality_payload(prompt, "vision")
        if kind == "not_applicable":
            return _not_applicable_result(
                task_id, self.expert_id, self.model_version, payload, started
            )
        if kind == "error":
            return _error_result(
                task_id, self.expert_id, self.model_version, payload, started,
                active_parameters=self._active_parameters(),
            )
        if self.model is None:
            return _not_applicable_result(
                task_id,
                self.expert_id,
                self.model_version,
                "vision-v2 checkpoint not loaded",
                started,
            )
        if "image" not in payload:
            return _error_result(
                task_id,
                self.expert_id,
                self.model_version,
                "vision payload requires 'image'",
                started,
                active_parameters=self._active_parameters(),
            )
        return self.predict(task_id, payload["image"], started=started)


class VisualReasoningExpert:
    """SHA-256-verified spatial VQA fusion ExpertAdapter (P22-v2)."""

    expert_id = "visual-fusion-v2"

    def __init__(
        self,
        *,
        model: Any = None,
        tokenizer: Any = None,
        pad_id: int = 0,
        max_text_tokens: int = 32,
        scene_size: int = 56,
        variant: str = "projection",
        checkpoint_sha256: str | None = None,
        calibrator: dict[str, Any] | None = None,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.pad_id = pad_id
        self.max_text_tokens = max_text_tokens
        self.scene_size = scene_size
        self.model_version = f"visual-fusion-v2-{variant}"
        self.checkpoint_sha256 = checkpoint_sha256
        self.calibrator = calibrator

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: Path,
        *,
        root: Path | None = None,
        calibrator_path: Path | None = None,
    ) -> VisualReasoningExpert:
        import torch

        from hai.common.checkpoints import verify_and_load_checkpoint
        from hai.data.pipeline import sha256_file
        from hai.models.fusion import FusionModelV2

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = verify_and_load_checkpoint(checkpoint_path, map_location=device)
        cfg = ckpt["config"]
        variant = str(ckpt.get("variant", "projection"))
        vocab_size = int(ckpt["vocab_size"])
        pad_id = int(ckpt.get("pad_id", 0))
        tokenizer, _ = _resolve_bpe_assets(root)
        if int(tokenizer.get_vocab_size()) != vocab_size:
            from hai.decoding.pda import build_fallback_bpe_assets

            fb_tok, _ = build_fallback_bpe_assets()
            if int(fb_tok.get_vocab_size()) == vocab_size:
                tokenizer = fb_tok
        model = FusionModelV2(cfg, vocab_size, variant, pad_id=pad_id).to(device)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        return cls(
            model=model,
            tokenizer=tokenizer,
            pad_id=pad_id,
            max_text_tokens=int(cfg.get("max_text_tokens", 32)),
            scene_size=int(cfg.get("scene_size", 56)),
            variant=variant,
            checkpoint_sha256=sha256_file(checkpoint_path),
            calibrator=_load_optional_calibrator(calibrator_path),
        )

    def _active_parameters(self) -> int:
        return int(self.model.parameter_count()) if self.model is not None else 0

    def predict(
        self, task_id: str, image: Any, question: str, *, started: float | None = None
    ) -> ExpertResult:
        t0 = started if started is not None else time.perf_counter()
        if self.model is None or self.tokenizer is None:
            return _not_applicable_result(
                task_id,
                self.expert_id,
                self.model_version,
                "visual-fusion-v2 checkpoint not loaded",
                t0,
            )
        import torch

        from hai.models.fusion import VQA_V2_ANSWERS

        if not isinstance(question, str) or not question.strip():
            return _error_result(
                task_id,
                self.expert_id,
                self.model_version,
                "visual_qa payload requires non-empty 'question'",
                t0,
                active_parameters=self._active_parameters(),
            )
        try:
            normed = _normalize_image_array(np.asarray(image, dtype=np.float32), self.scene_size)
        except (TypeError, ValueError) as exc:
            return _error_result(
                task_id, self.expert_id, self.model_version, str(exc), t0,
                active_parameters=self._active_parameters(),
            )

        device = next(self.model.parameters()).device
        img_t = torch.from_numpy(normed).unsqueeze(0).unsqueeze(0).to(device)
        enc = self.tokenizer.encode(question).ids[: self.max_text_tokens] or [self.pad_id]
        tok_t = torch.full((1, self.max_text_tokens), self.pad_id, dtype=torch.long, device=device)
        mask_t = torch.zeros((1, self.max_text_tokens), dtype=torch.bool, device=device)
        tok_t[0, : len(enc)] = torch.tensor(enc, dtype=torch.long, device=device)
        mask_t[0, : len(enc)] = True
        with torch.no_grad():
            probs = torch.softmax(self.model(img_t, tok_t, mask_t), dim=-1)[0]
        conf = float(probs.max().cpu())
        pred_id = int(probs.argmax().cpu())
        ans = VQA_V2_ANSWERS[pred_id]
        cal_conf = _apply_optional_calibrator(self.calibrator, conf)
        return ExpertResult(
            schema_version="1.0",
            task_id=task_id,
            expert_id=self.expert_id,
            model_version=self.model_version,
            answer=ans,
            raw_score=conf,
            raw_confidence=conf,
            calibrated_confidence=cal_conf,
            evidence=[
                EvidenceRef(
                    "visual_qa_inference",
                    task_id,
                    {
                        "pred_id": pred_id,
                        "checkpoint_sha256": self.checkpoint_sha256,
                        "active_parameters": self._active_parameters(),
                    },
                )
            ],
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            metadata={
                "modality": "visual_qa",
                "device": str(device),
                "active_parameters": self._active_parameters(),
                "checkpoint_sha256": self.checkpoint_sha256,
            },
        )

    def answer(self, task_id: str, prompt: str) -> ExpertResult:
        started = time.perf_counter()
        kind, payload = _parse_modality_payload(prompt, "visual_qa")
        if kind == "not_applicable":
            return _not_applicable_result(
                task_id, self.expert_id, self.model_version, payload, started
            )
        if kind == "error":
            return _error_result(
                task_id, self.expert_id, self.model_version, payload, started,
                active_parameters=self._active_parameters(),
            )
        if self.model is None:
            return _not_applicable_result(
                task_id,
                self.expert_id,
                self.model_version,
                "visual-fusion-v2 checkpoint not loaded",
                started,
            )
        if "image" not in payload or "question" not in payload:
            return _error_result(
                task_id,
                self.expert_id,
                self.model_version,
                "visual_qa payload requires 'image' and 'question'",
                started,
                active_parameters=self._active_parameters(),
            )
        return self.predict(task_id, payload["image"], payload["question"], started=started)


class AudioExpert:
    """SHA-256-verified Log-Mel AudioConformerTiny ExpertAdapter (P23-v2)."""

    expert_id = "audio-v2"
    model_version = "audio-v2"

    def __init__(
        self,
        *,
        model: Any = None,
        checkpoint_sha256: str | None = None,
        calibrator: dict[str, Any] | None = None,
    ) -> None:
        self.model = model
        self.checkpoint_sha256 = checkpoint_sha256
        self.calibrator = calibrator

    @classmethod
    def from_checkpoint(
        cls, checkpoint_path: Path, calibrator_path: Path | None = None
    ) -> AudioExpert:
        import torch

        from hai.common.checkpoints import verify_and_load_checkpoint
        from hai.data.pipeline import sha256_file
        from hai.models.audio import AudioConformerTiny

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = verify_and_load_checkpoint(checkpoint_path, map_location=device)
        model = AudioConformerTiny(ckpt["config"]).to(device)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        return cls(
            model=model,
            checkpoint_sha256=sha256_file(checkpoint_path),
            calibrator=_load_optional_calibrator(calibrator_path),
        )

    def _active_parameters(self) -> int:
        return int(self.model.parameter_count()) if self.model is not None else 0

    def predict(self, task_id: str, waveform: Any, *, started: float | None = None) -> ExpertResult:
        t0 = started if started is not None else time.perf_counter()
        if self.model is None:
            return _not_applicable_result(
                task_id, self.expert_id, self.model_version, "audio-v2 checkpoint not loaded", t0
            )
        import torch

        try:
            wav = np.asarray(waveform, dtype=np.float32)
        except (TypeError, ValueError) as exc:
            return _error_result(
                task_id, self.expert_id, self.model_version, str(exc), t0,
                active_parameters=self._active_parameters(),
            )
        if wav.ndim != 1 or wav.shape[0] < 16 or not np.isfinite(wav).all():
            return _error_result(
                task_id,
                self.expert_id,
                self.model_version,
                f"expected finite 1D waveform (len >= 16), got shape={wav.shape}",
                t0,
                active_parameters=self._active_parameters(),
            )
        device = next(self.model.parameters()).device
        wt = torch.from_numpy(wav).unsqueeze(0).to(device)
        lt = torch.tensor([len(wav)], dtype=torch.long, device=device)
        with torch.no_grad():
            probs = torch.softmax(self.model(wt, lt), dim=-1)[0]
        conf = float(probs.max().cpu())
        pred_digit = int(probs.argmax().cpu())
        cal_conf = _apply_optional_calibrator(self.calibrator, conf)
        return ExpertResult(
            schema_version="1.0",
            task_id=task_id,
            expert_id=self.expert_id,
            model_version=self.model_version,
            answer=str(pred_digit),
            raw_score=conf,
            raw_confidence=conf,
            calibrated_confidence=cal_conf,
            evidence=[
                EvidenceRef(
                    "audio_digit_classification",
                    task_id,
                    {
                        "samples": len(wav),
                        "checkpoint_sha256": self.checkpoint_sha256,
                        "active_parameters": self._active_parameters(),
                    },
                )
            ],
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            metadata={
                "modality": "audio",
                "device": str(device),
                "active_parameters": self._active_parameters(),
                "checkpoint_sha256": self.checkpoint_sha256,
            },
        )

    def answer(self, task_id: str, prompt: str) -> ExpertResult:
        started = time.perf_counter()
        kind, payload = _parse_modality_payload(prompt, "audio")
        if kind == "not_applicable":
            return _not_applicable_result(
                task_id, self.expert_id, self.model_version, payload, started
            )
        if kind == "error":
            return _error_result(
                task_id, self.expert_id, self.model_version, payload, started,
                active_parameters=self._active_parameters(),
            )
        if self.model is None:
            return _not_applicable_result(
                task_id,
                self.expert_id,
                self.model_version,
                "audio-v2 checkpoint not loaded",
                started,
            )
        if "waveform" not in payload:
            return _error_result(
                task_id,
                self.expert_id,
                self.model_version,
                "audio payload requires 'waveform'",
                started,
                active_parameters=self._active_parameters(),
            )
        return self.predict(task_id, payload["waveform"], started=started)


class SpeechASRExpert:
    """SHA-256-verified variable-length CTCAudioASR ExpertAdapter (P24-v2)."""

    expert_id = "speech-asr-v2"
    model_version = "speech-asr-v2"

    def __init__(
        self,
        *,
        model: Any = None,
        checkpoint_sha256: str | None = None,
        calibrator: dict[str, Any] | None = None,
    ) -> None:
        self.model = model
        self.checkpoint_sha256 = checkpoint_sha256
        self.calibrator = calibrator

    @classmethod
    def from_checkpoint(
        cls, checkpoint_path: Path, calibrator_path: Path | None = None
    ) -> SpeechASRExpert:
        import torch

        from hai.common.checkpoints import verify_and_load_checkpoint
        from hai.data.pipeline import sha256_file
        from hai.models.speech import CTCAudioASR

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = verify_and_load_checkpoint(checkpoint_path, map_location=device)
        model = CTCAudioASR(ckpt["config"]).to(device)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        return cls(
            model=model,
            checkpoint_sha256=sha256_file(checkpoint_path),
            calibrator=_load_optional_calibrator(calibrator_path),
        )

    def _active_parameters(self) -> int:
        return int(self.model.parameter_count()) if self.model is not None else 0

    def predict(self, task_id: str, waveform: Any, *, started: float | None = None) -> ExpertResult:
        t0 = started if started is not None else time.perf_counter()
        if self.model is None:
            return _not_applicable_result(
                task_id,
                self.expert_id,
                self.model_version,
                "speech-asr-v2 checkpoint not loaded",
                t0,
            )
        import torch

        from hai.models.speech import greedy_ctc_decode

        try:
            wav = np.asarray(waveform, dtype=np.float32)
        except (TypeError, ValueError) as exc:
            return _error_result(
                task_id, self.expert_id, self.model_version, str(exc), t0,
                active_parameters=self._active_parameters(),
            )
        if wav.ndim != 1 or wav.shape[0] < 16 or not np.isfinite(wav).all():
            return _error_result(
                task_id,
                self.expert_id,
                self.model_version,
                f"expected finite 1D waveform (len >= 16), got shape={wav.shape}",
                t0,
                active_parameters=self._active_parameters(),
            )
        device = next(self.model.parameters()).device
        wt = torch.from_numpy(wav).unsqueeze(0).to(device)
        lt = torch.tensor([len(wav)], dtype=torch.long, device=device)
        with torch.no_grad():
            log_probs, out_lengths = self.model(wt, lt)
            transcript = greedy_ctc_decode(log_probs, out_lengths)[0]
            valid_frames = int(out_lengths[0].cpu())
            frame_probs = torch.exp(log_probs[0, :valid_frames]).max(dim=-1).values
            conf = float(frame_probs.mean().cpu()) if valid_frames > 0 else 0.0
        cal_conf = _apply_optional_calibrator(self.calibrator, conf)
        return ExpertResult(
            schema_version="1.0",
            task_id=task_id,
            expert_id=self.expert_id,
            model_version=self.model_version,
            answer=transcript,
            raw_score=conf,
            raw_confidence=conf,
            calibrated_confidence=cal_conf,
            evidence=[
                EvidenceRef(
                    "ctc_asr_decode",
                    task_id,
                    {
                        "samples": len(wav),
                        "frames": valid_frames,
                        "checkpoint_sha256": self.checkpoint_sha256,
                        "active_parameters": self._active_parameters(),
                    },
                )
            ],
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            metadata={
                "modality": "speech_asr",
                "device": str(device),
                "active_parameters": self._active_parameters(),
                "checkpoint_sha256": self.checkpoint_sha256,
            },
        )

    def answer(self, task_id: str, prompt: str) -> ExpertResult:
        started = time.perf_counter()
        kind, payload = _parse_modality_payload(prompt, "speech_asr")
        if kind == "not_applicable":
            return _not_applicable_result(
                task_id, self.expert_id, self.model_version, payload, started
            )
        if kind == "error":
            return _error_result(
                task_id, self.expert_id, self.model_version, payload, started,
                active_parameters=self._active_parameters(),
            )
        if self.model is None:
            return _not_applicable_result(
                task_id,
                self.expert_id,
                self.model_version,
                "speech-asr-v2 checkpoint not loaded",
                started,
            )
        if "waveform" not in payload:
            return _error_result(
                task_id,
                self.expert_id,
                self.model_version,
                "speech_asr payload requires 'waveform'",
                started,
                active_parameters=self._active_parameters(),
            )
        return self.predict(task_id, payload["waveform"], started=started)


def _pick_retained_fusion_dir(root: Path) -> Path | None:
    base = root / "artifacts" / "multimodal" / "fusion-v2"
    candidates: list[tuple[float, Path]] = []
    for variant in ("cross-attention", "projection"):
        vdir = base / variant
        ckpt = vdir / "checkpoint.pt"
        if not ckpt.is_file():
            continue
        acc = -1.0
        meta_path = vdir / "metadata.json"
        if meta_path.is_file():
            try:
                meta_obj = json.loads(meta_path.read_text(encoding="utf-8"))
                acc = float(meta_obj.get("validation_accuracy", -1.0))
            except (json.JSONDecodeError, TypeError, ValueError):
                acc = -1.0
        # Slight tie-breaker preference for simpler projection if validation accuracy ties
        score = acc + (1e-6 if variant == "projection" else 0.0)
        candidates.append((score, vdir))
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0], reverse=True)
    return candidates[0][1]


def stage3_experts(
    root: Path | None = None,
    *,
    require_real_checkpoints: bool = False,
) -> dict[str, ExpertAdapter]:
    """Build Stage 3 graph/vision/multimodal/audio/ASR ExpertAdapters via SHA-256 checkpoints."""
    base = root or Path.cwd()
    gnn_ckpt = base / "artifacts/gnn/gnn-v2/model.pt"
    gnn_cal = base / "artifacts/gnn/gnn-v2/calibrator.json"
    vis_ckpt = base / "artifacts/vision/vision-v2/checkpoint.pt"
    vis_cal = base / "artifacts/vision/vision-v2/calibrator.json"
    fus_dir = _pick_retained_fusion_dir(base)
    aud_ckpt = base / "artifacts/audio/audio-v2/checkpoint.pt"
    aud_cal = base / "artifacts/audio/audio-v2/calibrator.json"
    asr_ckpt = base / "artifacts/audio/audio-v2/asr/checkpoint.pt"

    pool: dict[str, ExpertAdapter] = {
        "gnn-v2": (
            GraphNeuralExpert.from_checkpoint(gnn_ckpt, gnn_cal)
            if gnn_ckpt.is_file()
            else GraphNeuralExpert()
        ),
        "vision-v2": (
            VisionExpert.from_checkpoint(vis_ckpt, vis_cal)
            if vis_ckpt.is_file()
            else VisionExpert()
        ),
        "visual-fusion-v2": (
            VisualReasoningExpert.from_checkpoint(
                fus_dir / "checkpoint.pt",
                root=base,
                calibrator_path=fus_dir / "calibrator.json",
            )
            if fus_dir is not None
            else VisualReasoningExpert()
        ),
        "audio-v2": (
            AudioExpert.from_checkpoint(aud_ckpt, aud_cal)
            if aud_ckpt.is_file()
            else AudioExpert()
        ),
        "speech-asr-v2": (
            SpeechASRExpert.from_checkpoint(asr_ckpt)
            if asr_ckpt.is_file()
            else SpeechASRExpert()
        ),
    }

    if require_real_checkpoints:
        missing = [
            eid for eid, adapter in pool.items() if getattr(adapter, "model", None) is None
        ]
        if missing:
            raise ValueError(
                f"require_real_checkpoints=True missing Stage 3 checkpoints: {missing}"
            )
    return pool


def all_experts(
    *,
    train_records: list[dict[str, Any]] | None = None,
    neural_models: dict[str, tuple[Any, Any]] | None = None,
    root: Path | None = None,
    require_real_checkpoints: bool = False,
) -> dict[str, ExpertAdapter]:
    """Return the unified 11-specialist pool (`core_experts` + `stage3_experts`)."""
    pool = core_experts(
        train_records=train_records,
        neural_models=neural_models,
        root=root,
        require_real_checkpoints=require_real_checkpoints,
    )
    pool.update(
        stage3_experts(
            root=root,
            require_real_checkpoints=require_real_checkpoints,
        )
    )
    return pool
