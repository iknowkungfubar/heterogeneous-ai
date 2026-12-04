from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from hai.data.pipeline import _repo_path, sha256_file


class WTableGovernanceError(ValueError):
    """Raised when wtable compilation, provenance, or edit overlay rules are violated."""


# 18 functional channels across the 6 groups defined in heterogeneous-edge-intelligence-v2.md
CHANNEL_NAMES: tuple[str, ...] = (
    # Group 1: N-gram channels (orders 1 to 5) — 5 channels
    "ngram_1",
    "ngram_2",
    "ngram_3",
    "ngram_4",
    "ngram_5",
    # Group 2: Skip-gram channels (interrupted patterns) — 3 channels
    "skip_1_1",  # (t-2, t) -> t+1
    "skip_2_1",  # (t-3, t) -> t+1
    "skip_1_1_lag",  # (t-3, t-1) -> t+1
    # Group 3: Synonym cluster channels — 2 channels
    "synonym_left",
    "synonym_right",
    # Group 4: Concept association PMI channels — 2 channels
    "pmi_window_4",
    "pmi_window_8",
    # Group 5: Syntactic and factual rule channels — 2 channels
    "syntactic_shape",
    "factual_pattern",
    # Group 6: Dynamic in-context document channels — 4 channels
    "ic_unigram",
    "ic_bigram",
    "ic_trigram",
    "ic_recency",
)
NUM_CHANNELS = len(CHANNEL_NAMES)
STATIC_CHANNEL_COUNT = 14
IN_CONTEXT_OFFSET = 14


def _token_shape_bucket(piece: str) -> int:
    stripped = piece.strip()
    if not stripped:
        return 0
    if stripped.isdigit():
        return 1
    if stripped.isalpha():
        if stripped.isupper():
            return 2
        if stripped[0].isupper():
            return 3
        return 4
    if all(ch in "+-*/=<>()[]{},.:;" for ch in stripped):
        return 5
    if any(ch.isdigit() for ch in stripped) and any(ch.isalpha() for ch in stripped):
        return 6
    return 7


def _hash_key(values: tuple[int, ...], num_buckets: int) -> int:
    acc = 0x9E3779B1
    for idx, val in enumerate(values):
        acc ^= ((int(val) + 1) * (0x85EBCA6B + idx * 0xC2B2AE35)) & 0xFFFFFFFF
        acc = ((acc << 13) | (acc >> 19)) & 0xFFFFFFFF
    return int(acc % max(1, num_buckets))


def _hash_key_np(cols: list[np.ndarray], num_buckets: int) -> np.ndarray:
    """Vectorized NumPy equivalent of `_hash_key` using uint64 wrapping 32-bit math."""
    n = len(cols[0])
    acc = np.full(n, 0x9E3779B1, dtype=np.uint64)
    mask = np.uint64(0xFFFFFFFF)
    shift_13 = np.uint64(13)
    shift_19 = np.uint64(19)
    one = np.uint64(1)
    for idx, col in enumerate(cols):
        mult = np.uint64((0x85EBCA6B + idx * 0xC2B2AE35) & 0xFFFFFFFF)
        acc = (acc ^ (((col.astype(np.uint64) + one) * mult) & mask)) & mask
        acc = ((acc << shift_13) | (acc >> shift_19)) & mask
    return (acc % np.uint64(max(1, num_buckets))).astype(np.int64)


def _top_k_from_counts(
    counts: Counter[int],
    top_k: int,
    smoothing: float = 0.5,
) -> list[tuple[int, float]]:
    if not counts:
        return []
    total = sum(counts.values()) + smoothing * len(counts)
    scored = [
        (int(tok), float(math.log((cnt + smoothing) / total)))
        for tok, cnt in counts.most_common(top_k)
    ]
    return scored


def _top_k_from_row(
    row_counts: np.ndarray, top_k: int, smoothing: float = 0.5
) -> tuple[np.ndarray, np.ndarray]:
    nz_toks = np.nonzero(row_counts)[0]
    if nz_toks.size == 0:
        return _entries_to_arrays([], top_k)
    nz_cnts = row_counts[nz_toks]
    total = float(nz_cnts.sum()) + smoothing * float(nz_toks.size)
    # Match Counter.most_common tie-breaking deterministically on (-count, token_id)
    order = np.lexsort((nz_toks, -nz_cnts))[:top_k]
    ids = np.zeros(top_k, dtype=np.int64)
    scores = np.full(top_k, -12.0, dtype=np.float32)
    for i, pos in enumerate(order):
        ids[i] = int(nz_toks[pos])
        scores[i] = float(math.log((float(nz_cnts[pos]) + smoothing) / total))
    return ids, scores


@dataclass(frozen=True)
class VerifiedEditRecord:
    """Provenance-gated atomic factual edit record (Eq. 11)."""

    subject_canonical: str
    key_vector: tuple[float, ...]
    answer_tokens: tuple[int, ...]
    provenance: dict[str, Any]
    verified: bool = True
    aliases: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.verified:
            raise WTableGovernanceError(
                f"refusing unverified edit record for subject {self.subject_canonical!r}"
            )
        if not self.subject_canonical.strip():
            raise WTableGovernanceError("edit record subject_canonical must be non-empty")
        if not self.answer_tokens:
            raise WTableGovernanceError("edit record answer_tokens must be non-empty")
        if not self.provenance:
            raise WTableGovernanceError("edit record must carry explicit provenance")


@dataclass
class _EditCursor:
    record_idx: int
    step: int = 0


class VerifiedEditOverlay:
    """Zero-training non-gradient edit overlay with multi-token continuation cursor."""

    def __init__(self, similarity_threshold: float = 0.7) -> None:
        self.similarity_threshold = float(similarity_threshold)
        self.records: list[VerifiedEditRecord] = []
        self._alias_index: dict[str, list[int]] = defaultdict(list)

    def add_record(self, record: VerifiedEditRecord) -> None:
        if not record.verified:
            raise WTableGovernanceError("unverified edit record cannot be promoted")
        idx = len(self.records)
        self.records.append(record)
        for key in (record.subject_canonical, *record.aliases):
            norm = key.strip().lower()
            if norm:
                self._alias_index[norm].append(idx)

    def retrieve_candidates(self, context_text: str) -> list[int]:
        lowered = context_text.lower()
        matches: list[int] = []
        seen: set[int] = set()
        for alias, indices in self._alias_index.items():
            if alias in lowered:
                for idx in indices:
                    if idx not in seen:
                        seen.add(idx)
                        matches.append(idx)
        return matches

    @staticmethod
    def _cosine(left: np.ndarray, right: tuple[float, ...]) -> float:
        r_arr = np.asarray(right, dtype=np.float64)
        if left.shape != r_arr.shape:
            return -1.0
        l_norm = float(np.linalg.norm(left))
        r_norm = float(np.linalg.norm(r_arr))
        if l_norm <= 1e-12 or r_norm <= 1e-12:
            return -1.0
        return float(np.dot(left, r_arr) / (l_norm * r_norm))

    def select_best_edit(
        self, context_text: str, hidden_state: np.ndarray | list[float]
    ) -> tuple[int, float] | None:
        candidates = self.retrieve_candidates(context_text)
        if not candidates:
            return None
        vec = np.asarray(hidden_state, dtype=np.float64)
        best_idx = -1
        best_sim = -1.0
        for idx in candidates:
            record = self.records[idx]
            if not record.verified:
                continue
            sim = self._cosine(vec, record.key_vector)
            if sim > best_sim:
                best_sim = sim
                best_idx = idx
        if best_idx >= 0 and best_sim >= self.similarity_threshold:
            return best_idx, best_sim
        return None

    def next_token_boost(
        self,
        context_text: str,
        hidden_state: np.ndarray | list[float],
        cursor: _EditCursor | None = None,
        boost_logit: float = 12.0,
    ) -> tuple[tuple[int, float] | None, _EditCursor | None]:
        if cursor is not None:
            record = self.records[cursor.record_idx]
            if cursor.step < len(record.answer_tokens):
                tok = record.answer_tokens[cursor.step]
                next_step = cursor.step + 1
                next_cursor = (
                    _EditCursor(cursor.record_idx, next_step)
                    if next_step < len(record.answer_tokens)
                    else None
                )
                return (tok, boost_logit), next_cursor
            return None, None

        selected = self.select_best_edit(context_text, hidden_state)
        if selected is None:
            return None, None
        idx, _ = selected
        record = self.records[idx]
        tok = record.answer_tokens[0]
        next_cursor = _EditCursor(idx, 1) if len(record.answer_tokens) > 1 else None
        return (tok, boost_logit), next_cursor


@dataclass
class WTableBank:
    """Frozen 18-channel sparse lookup table bank compiled strictly from TRAIN."""

    vocab_size: int
    top_k: int
    num_buckets: int
    source_sha256: str
    tokenizer_sha256: str
    split: str
    unigram_ids: np.ndarray  # (top_k,)
    unigram_scores: np.ndarray  # (top_k,)
    channel_tables: list[dict[int, tuple[np.ndarray, np.ndarray]]]
    token_shape_buckets: np.ndarray  # (vocab_size,)
    left_synonym_clusters: np.ndarray  # (vocab_size,)
    right_synonym_clusters: np.ndarray  # (vocab_size,)
    metadata: dict[str, Any] = field(default_factory=dict)
    edit_overlay: VerifiedEditOverlay = field(default_factory=VerifiedEditOverlay)
    _dense_cache: tuple[np.ndarray, np.ndarray] | None = field(
        default=None, init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        if self.split != "train":
            raise WTableGovernanceError(
                f"WTableBank may only be compiled from TRAIN split, got {self.split!r}"
            )
        if len(self.channel_tables) != STATIC_CHANNEL_COUNT:
            raise WTableGovernanceError(
                f"expected {STATIC_CHANNEL_COUNT} static channels, got {len(self.channel_tables)}"
            )

    def dense_static_tables(self) -> tuple[np.ndarray, np.ndarray]:
        """Materialize dense lookup tensors (14, width, top_k) for vectorized/GPU lookup."""
        if self._dense_cache is not None:
            return self._dense_cache
        width = max(self.num_buckets, 64, 8)
        k = self.top_k
        dense_ids = np.zeros((STATIC_CHANNEL_COUNT, width, k), dtype=np.int64)
        dense_scores = np.full((STATIC_CHANNEL_COUNT, width, k), -12.0, dtype=np.float32)
        dense_ids[0, :, :] = self.unigram_ids[:k]
        dense_scores[0, :, :] = self.unigram_scores[:k]
        for ch_idx in range(1, STATIC_CHANNEL_COUNT):
            for key, (c_ids, c_scores) in self.channel_tables[ch_idx].items():
                if 0 <= key < width:
                    dense_ids[ch_idx, key, :] = c_ids[:k]
                    dense_scores[ch_idx, key, :] = c_scores[:k]
        object.__setattr__(self, "_dense_cache", (dense_ids, dense_scores))
        return dense_ids, dense_scores

    @staticmethod
    def _in_context_sequence_arrays(
        seq: list[int], k: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute channels 14..17 across all T positions in O(T) per sequence."""
        seq_len = len(seq)
        ic_ids = np.zeros((seq_len, 4, k), dtype=np.int64)
        ic_scores = np.full((seq_len, 4, k), -12.0, dtype=np.float32)
        uni: Counter[int] = Counter()
        bi: dict[int, Counter[int]] = defaultdict(Counter)
        tri: dict[tuple[int, int], Counter[int]] = defaultdict(Counter)

        for t_idx, tok in enumerate(seq):
            if t_idx >= 1:
                bi[seq[t_idx - 1]][tok] += 1
            if t_idx >= 2:
                tri[(seq[t_idx - 2], seq[t_idx - 1])][tok] += 1
            uni[tok] += 1

            # 14: ic_unigram
            u_ids, u_sc = _entries_to_arrays(_top_k_from_counts(uni, k), k)
            ic_ids[t_idx, 0, :] = u_ids
            ic_scores[t_idx, 0, :] = u_sc

            # 15: ic_bigram (previous occurrences of `tok` followed by next token)
            b_ids, b_sc = _entries_to_arrays(_top_k_from_counts(bi.get(tok, Counter()), k), k)
            ic_ids[t_idx, 1, :] = b_ids
            ic_scores[t_idx, 1, :] = b_sc

            # 16: ic_trigram (previous occurrences of `(seq[t-1], tok)` followed by next token)
            if t_idx >= 1:
                t_counts = tri.get((seq[t_idx - 1], tok), Counter())
                t_ids, t_sc = _entries_to_arrays(_top_k_from_counts(t_counts, k), k)
                ic_ids[t_idx, 2, :] = t_ids
                ic_scores[t_idx, 2, :] = t_sc

            # 17: ic_recency over trailing 32-token window
            rec: dict[int, float] = {}
            start = max(0, t_idx - 31)
            for idx in range(start, t_idx + 1):
                rtok = seq[idx]
                rec[rtok] = rec.get(rtok, 0.0) + math.exp(-0.15 * (t_idx - idx))
            ranked_rec = sorted(rec.items(), key=lambda item: (-item[1], item[0]))[:k]
            total_rec = sum(w for _, w in ranked_rec) or 1.0
            rec_entries = [(rt, math.log(max(w / total_rec, 1e-6))) for rt, w in ranked_rec]
            r_ids, r_sc = _entries_to_arrays(rec_entries, k)
            ic_ids[t_idx, 3, :] = r_ids
            ic_scores[t_idx, 3, :] = r_sc
        return ic_ids, ic_scores

    def _in_context_channels(
        self, prefix: list[int]
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        k = self.top_k
        out: list[tuple[np.ndarray, np.ndarray]] = []
        # 14: ic_unigram
        uni = Counter(prefix)
        out.append(_entries_to_arrays(_top_k_from_counts(uni, k), k))

        # 15: ic_bigram (matches on prefix[-1])
        bi: Counter[int] = Counter()
        if len(prefix) >= 2:
            last = prefix[-1]
            for i in range(len(prefix) - 1):
                if prefix[i] == last:
                    bi[prefix[i + 1]] += 1
        out.append(_entries_to_arrays(_top_k_from_counts(bi, k), k))

        # 16: ic_trigram (matches on prefix[-2:])
        tri: Counter[int] = Counter()
        if len(prefix) >= 3:
            p2 = (prefix[-2], prefix[-1])
            for i in range(len(prefix) - 2):
                if (prefix[i], prefix[i + 1]) == p2:
                    tri[prefix[i + 2]] += 1
        out.append(_entries_to_arrays(_top_k_from_counts(tri, k), k))

        # 17: ic_recency (exponentially decayed recent tokens)
        rec: dict[int, float] = {}
        length = len(prefix)
        for idx in range(max(0, length - 32), length):
            tok = prefix[idx]
            weight = math.exp(-0.15 * (length - 1 - idx))
            rec[tok] = rec.get(tok, 0.0) + weight
        ranked_rec = sorted(rec.items(), key=lambda item: (-item[1], item[0]))[:k]
        total_rec = sum(w for _, w in ranked_rec) or 1.0
        rec_entries = [(tok, math.log(max(w / total_rec, 1e-6))) for tok, w in ranked_rec]
        out.append(_entries_to_arrays(rec_entries, k))
        return out

    def _static_keys_at_pos(self, prefix: list[int]) -> list[int | None]:
        t = len(prefix) - 1
        last1 = prefix[t]
        last2 = (prefix[t - 1], prefix[t]) if t >= 1 else None
        last3 = (prefix[t - 2], prefix[t - 1], prefix[t]) if t >= 2 else None
        last4 = (prefix[t - 3], prefix[t - 2], prefix[t - 1], prefix[t]) if t >= 3 else None

        b = self.num_buckets
        keys: list[int | None] = [
            0,  # 0: ngram_1 (global unigram)
            _hash_key((last1,), b),  # 1: ngram_2
            _hash_key(last2, b) if last2 is not None else None,  # 2: ngram_3
            _hash_key(last3, b) if last3 is not None else None,  # 3: ngram_4
            _hash_key(last4, b) if last4 is not None else None,  # 4: ngram_5
            _hash_key((prefix[t - 2], prefix[t]), b) if t >= 2 else None,  # 5: skip_1_1
            _hash_key((prefix[t - 3], prefix[t]), b) if t >= 3 else None,  # 6: skip_2_1
            _hash_key((prefix[t - 3], prefix[t - 1]), b) if t >= 3 else None,  # 7: skip_1_1_lag
            int(self.left_synonym_clusters[last1 % self.vocab_size]),  # 8: synonym_left
            int(self.right_synonym_clusters[last1 % self.vocab_size]),  # 9: synonym_right
            _hash_key((last1,), b),  # 10: pmi_window_4
            _hash_key(last2 if last2 is not None else (last1,), b),  # 11: pmi_window_8
            int(self.token_shape_buckets[last1 % self.vocab_size]),  # 12: syntactic_shape
            _hash_key(last2 if last2 is not None else (last1,), b),  # 13: factual_pattern
        ]
        return keys

    def query_top_k_batch(
        self, token_ids: np.ndarray | list[list[int]], top_k: int | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (candidate_ids, candidate_scores) of shape (B, T, 18, K)."""
        arr = np.asarray(token_ids, dtype=np.int64)
        if arr.ndim != 2:
            raise WTableGovernanceError("token_ids must be a 2D array of shape (B, T)")
        k = min(self.top_k, top_k or self.top_k)
        bsz, seq_len = arr.shape
        out_ids = np.zeros((bsz, seq_len, NUM_CHANNELS, k), dtype=np.int64)
        out_scores = np.full((bsz, seq_len, NUM_CHANNELS, k), -12.0, dtype=np.float32)
        if seq_len == 0 or bsz == 0:
            return out_ids, out_scores

        dense_ids, dense_scores = self.dense_static_tables()
        b = self.num_buckets
        flat_cur = arr.reshape(-1)
        flat_p1 = np.zeros_like(arr)
        flat_p2 = np.zeros_like(arr)
        flat_p3 = np.zeros_like(arr)
        if seq_len >= 2:
            flat_p1[:, 1:] = arr[:, :-1]
        if seq_len >= 3:
            flat_p2[:, 2:] = arr[:, :-2]
        if seq_len >= 4:
            flat_p3[:, 3:] = arr[:, :-3]
        p1 = flat_p1.reshape(-1)
        p2 = flat_p2.reshape(-1)
        p3 = flat_p3.reshape(-1)

        t_grid = np.broadcast_to(
            np.arange(seq_len, dtype=np.int64)[None, :], (bsz, seq_len)
        ).reshape(-1)

        # Channel 0: unigram
        out_ids[:, :, 0, :] = self.unigram_ids[:k]
        out_scores[:, :, 0, :] = self.unigram_scores[:k]

        k1 = _hash_key_np([flat_cur], b)
        k2 = _hash_key_np([p1, flat_cur], b)
        k3 = _hash_key_np([p2, p1, flat_cur], b)
        k4 = _hash_key_np([p3, p2, p1, flat_cur], b)
        k_s11 = _hash_key_np([p2, flat_cur], b)
        k_s21 = _hash_key_np([p3, flat_cur], b)
        k_s11_lag = _hash_key_np([p3, p1], b)
        k_lclust = self.left_synonym_clusters[flat_cur % self.vocab_size]
        k_rclust = self.right_synonym_clusters[flat_cur % self.vocab_size]
        k_shape = self.token_shape_buckets[flat_cur % self.vocab_size]
        k_pair_or_uni = np.where(t_grid >= 1, k2, k1)

        static_key_cols: dict[int, tuple[np.ndarray, int]] = {
            1: (k1, 0),
            2: (k2, 1),
            3: (k3, 2),
            4: (k4, 3),
            5: (k_s11, 2),
            6: (k_s21, 3),
            7: (k_s11_lag, 3),
            8: (k_lclust, 0),
            9: (k_rclust, 0),
            10: (k1, 0),
            11: (k_pair_or_uni, 0),
            12: (k_shape, 0),
            13: (k_pair_or_uni, 0),
        }
        for ch_idx, (keys_vec, min_t) in static_key_cols.items():
            ch_ids = dense_ids[ch_idx, keys_vec, :k].reshape(bsz, seq_len, k)
            ch_sc = dense_scores[ch_idx, keys_vec, :k].reshape(bsz, seq_len, k)
            if min_t > 0:
                valid = (t_grid >= min_t).reshape(bsz, seq_len, 1)
                ch_ids = np.where(valid, ch_ids, 0)
                ch_sc = np.where(valid, ch_sc, -12.0)
            out_ids[:, :, ch_idx, :] = ch_ids
            out_scores[:, :, ch_idx, :] = ch_sc

        for b_idx in range(bsz):
            ic_ids, ic_scores = self._in_context_sequence_arrays(arr[b_idx].tolist(), k)
            out_ids[b_idx, :, IN_CONTEXT_OFFSET:, :] = ic_ids
            out_scores[b_idx, :, IN_CONTEXT_OFFSET:, :] = ic_scores
        return out_ids, out_scores

    def predict_distribution(
        self,
        context_ids: list[int],
        channel_weights: list[float] | np.ndarray | None = None,
    ) -> dict[int, float]:
        """Compute normalized next-token probability map over compiled + in-context channels."""
        if not context_ids:
            probs = np.exp(self.unigram_scores)
            probs = probs / np.maximum(probs.sum(), 1e-12)
            return {
                int(tid): float(p)
                for tid, p in zip(self.unigram_ids, probs, strict=True)
                if tid >= 0
            }
        weights = (
            np.ones(NUM_CHANNELS, dtype=np.float64) / NUM_CHANNELS
            if channel_weights is None
            else np.asarray(channel_weights, dtype=np.float64)
        )
        weights = np.maximum(weights, 0.0)
        if weights.sum() <= 1e-12:
            weights = np.ones(NUM_CHANNELS, dtype=np.float64) / NUM_CHANNELS
        else:
            weights = weights / weights.sum()

        c_ids, c_scores = self.query_top_k_batch([context_ids], top_k=self.top_k)
        last_ids = c_ids[0, -1]
        last_scores = c_scores[0, -1]
        accum: dict[int, float] = {}
        for ch_idx in range(NUM_CHANNELS):
            w = float(weights[ch_idx])
            if w <= 0.0:
                continue
            ch_probs = np.exp(np.clip(last_scores[ch_idx], -20.0, 0.0))
            denom = float(ch_probs.sum())
            if denom <= 1e-12:
                continue
            ch_probs = ch_probs / denom
            for tok, prob in zip(last_ids[ch_idx], ch_probs, strict=True):
                tok_i = int(tok)
                if tok_i >= 0:
                    accum[tok_i] = accum.get(tok_i, 0.0) + w * float(prob)
        total = sum(accum.values())
        if total <= 1e-12:
            return {}
        return {tok: val / total for tok, val in accum.items()}


def _entries_to_arrays(
    entries: list[tuple[int, float]], top_k: int
) -> tuple[np.ndarray, np.ndarray]:
    ids = np.zeros(top_k, dtype=np.int64)
    scores = np.full(top_k, -12.0, dtype=np.float32)
    for idx, (tok, score) in enumerate(entries[:top_k]):
        ids[idx] = int(tok)
        scores[idx] = float(score)
    return ids, scores


def _bincount_channel_table(
    keys: np.ndarray,
    targets: np.ndarray,
    max_keys: int,
    vocab_size: int,
    top_k: int,
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    if keys.size == 0:
        return {}
    counts = np.bincount(
        keys.astype(np.int64) * vocab_size + targets.astype(np.int64),
        minlength=max_keys * vocab_size,
    ).reshape(max_keys, vocab_size)
    table: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for k_idx in np.nonzero(counts.any(axis=1))[0].tolist():
        table[int(k_idx)] = _top_k_from_row(counts[k_idx], top_k)
    return table


def _pmi_channel_table(
    keys: np.ndarray,
    targets: np.ndarray,
    bucket_probs: np.ndarray,
    unigram_probs: np.ndarray,
    num_buckets: int,
    vocab_size: int,
    top_k: int,
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    if keys.size == 0:
        return {}
    counts = np.bincount(
        keys.astype(np.int64) * vocab_size + targets.astype(np.int64),
        minlength=num_buckets * vocab_size,
    ).reshape(num_buckets, vocab_size)
    table: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for k_idx in np.nonzero(counts.any(axis=1))[0].tolist():
        row = counts[k_idx]
        nz = np.nonzero(row)[0]
        row_sum = float(row[nz].sum())
        p_b = max(float(bucket_probs[k_idx]), 1e-12)
        p_tgt = np.maximum(unigram_probs[nz], 1e-9)
        p_joint = row[nz].astype(np.float64) / max(1.0, row_sum)
        pmi = np.log(np.maximum(p_joint / np.maximum(p_b * p_tgt, 1e-12), 1e-9))
        pos_mask = pmi > 0.0
        if not np.any(pos_mask):
            continue
        pos_toks = nz[pos_mask]
        pos_scores = np.minimum(0.0, -4.0 + pmi[pos_mask])
        order = np.lexsort((pos_toks, -pos_scores))[:top_k]
        selected_toks = pos_toks[order]
        total = float(len(selected_toks)) * 1.5
        uniform_log = math.log(1.5 / max(total, 1e-9))
        entries = [(int(tok), float(uniform_log)) for tok in selected_toks]
        table[int(k_idx)] = _entries_to_arrays(entries, top_k)
    return table


def compile_wtable_from_token_sequences(
    token_sequences: list[list[int]],
    vocab_size: int,
    *,
    vocab_pieces: list[str] | None = None,
    split: str = "train",
    source_sha256: str = "",
    tokenizer_sha256: str = "",
    top_k: int = 8,
    num_buckets: int = 4096,
    num_clusters: int = 64,
) -> WTableBank:
    """Compile all 14 static channels deterministically strictly from TRAIN sequences."""
    if split != "train":
        raise WTableGovernanceError(
            f"wtable compilation is strictly restricted to split='train', got {split!r}"
        )
    if not token_sequences:
        raise WTableGovernanceError("cannot compile wtable from empty TRAIN sequences")

    pieces = vocab_pieces or [f"tok_{i}" for i in range(vocab_size)]
    shape_buckets = np.array(
        [_token_shape_bucket(pieces[i] if i < len(pieces) else "") for i in range(vocab_size)],
        dtype=np.int64,
    )

    flat_all = np.concatenate(
        [np.asarray(seq, dtype=np.int64) % vocab_size for seq in token_sequences if seq]
    )
    total_tokens = int(flat_all.size)
    if total_tokens == 0:
        raise WTableGovernanceError("cannot compile wtable from empty TRAIN sequences")
    unigram_vec = np.bincount(flat_all, minlength=vocab_size)
    uni_ids, uni_scores = _top_k_from_row(unigram_vec, top_k)

    # Vectorized fast path whenever dense bucket-vocab tables fit comfortably in RAM (<= 67M cells)
    if max(num_buckets, vocab_size) * vocab_size <= 67_108_864:
        lengths = np.array([len(seq) for seq in token_sequences if seq], dtype=np.int64)
        seq_ids = np.repeat(np.arange(len(lengths), dtype=np.int64), lengths)
        starts = np.zeros(len(lengths), dtype=np.int64)
        if len(lengths) > 1:
            np.cumsum(lengths[:-1], out=starts[1:])
        pos_in_seq = np.arange(total_tokens, dtype=np.int64) - np.repeat(starts, lengths)

        tok_p1 = np.zeros(total_tokens, dtype=np.int64)
        tok_p2 = np.zeros(total_tokens, dtype=np.int64)
        tok_p3 = np.zeros(total_tokens, dtype=np.int64)
        if total_tokens > 1:
            tok_p1[1:] = flat_all[:-1]
        if total_tokens > 2:
            tok_p2[2:] = flat_all[:-2]
        if total_tokens > 3:
            tok_p3[3:] = flat_all[:-3]

        has_nxt = np.zeros(total_tokens, dtype=bool)
        if total_tokens > 1:
            has_nxt[:-1] = seq_ids[:-1] == seq_ids[1:]
        nxt_all = np.zeros(total_tokens, dtype=np.int64)
        if total_tokens > 1:
            nxt_all[:-1] = flat_all[1:]

        tr_idx = np.nonzero(has_nxt)[0]
        cur = flat_all[tr_idx]
        nxt = nxt_all[tr_idx]
        p1 = tok_p1[tr_idx]
        p2 = tok_p2[tr_idx]
        p3 = tok_p3[tr_idx]
        m_p1 = pos_in_seq[tr_idx] >= 1
        m_p2 = pos_in_seq[tr_idx] >= 2
        m_p3 = pos_in_seq[tr_idx] >= 3

        channel_tables: list[dict[int, tuple[np.ndarray, np.ndarray]]] = [
            {} for _ in range(STATIC_CHANNEL_COUNT)
        ]

        empty_k = np.zeros((0,), dtype=np.int64)
        k1 = _hash_key_np([cur], num_buckets) if cur.size else empty_k
        k2 = _hash_key_np([p1[m_p1], cur[m_p1]], num_buckets) if np.any(m_p1) else empty_k
        k3 = (
            _hash_key_np([p2[m_p2], p1[m_p2], cur[m_p2]], num_buckets)
            if np.any(m_p2)
            else empty_k
        )
        k4 = (
            _hash_key_np([p3[m_p3], p2[m_p3], p1[m_p3], cur[m_p3]], num_buckets)
            if np.any(m_p3)
            else empty_k
        )
        ks11 = _hash_key_np([p2[m_p2], cur[m_p2]], num_buckets) if np.any(m_p2) else empty_k
        ks21 = _hash_key_np([p3[m_p3], cur[m_p3]], num_buckets) if np.any(m_p3) else empty_k
        ks11_lag = (
            _hash_key_np([p3[m_p3], p1[m_p3]], num_buckets) if np.any(m_p3) else empty_k
        )

        channel_tables[1] = _bincount_channel_table(k1, nxt, num_buckets, vocab_size, top_k)
        channel_tables[2] = _bincount_channel_table(k2, nxt[m_p1], num_buckets, vocab_size, top_k)
        channel_tables[3] = _bincount_channel_table(k3, nxt[m_p2], num_buckets, vocab_size, top_k)
        channel_tables[4] = _bincount_channel_table(k4, nxt[m_p3], num_buckets, vocab_size, top_k)
        channel_tables[5] = _bincount_channel_table(ks11, nxt[m_p2], num_buckets, vocab_size, top_k)
        channel_tables[6] = _bincount_channel_table(ks21, nxt[m_p3], num_buckets, vocab_size, top_k)
        channel_tables[7] = _bincount_channel_table(
            ks11_lag, nxt[m_p3], num_buckets, vocab_size, top_k
        )

        # Left/right context signatures from transition matrix
        lr_mat = (
            np.bincount(cur * vocab_size + nxt, minlength=vocab_size * vocab_size).reshape(
                vocab_size, vocab_size
            )
            if cur.size
            else np.zeros((vocab_size, vocab_size), dtype=np.int64)
        )
        left_clusters = np.zeros(vocab_size, dtype=np.int64)
        right_clusters = np.zeros(vocab_size, dtype=np.int64)
        for tok in range(vocab_size):
            l_row = lr_mat[:, tok]
            l_nz = np.nonzero(l_row)[0]
            if l_nz.size:
                l_ord = np.lexsort((l_nz, -l_row[l_nz]))[:3]
                l_sig = tuple(int(l_nz[i]) for i in l_ord)
            else:
                l_sig = (tok,)
            r_row = lr_mat[tok, :]
            r_nz = np.nonzero(r_row)[0]
            if r_nz.size:
                r_ord = np.lexsort((r_nz, -r_row[r_nz]))[:3]
                r_sig = tuple(int(r_nz[i]) for i in r_ord)
            else:
                r_sig = (tok,)
            left_clusters[tok] = _hash_key(l_sig, num_clusters)
            right_clusters[tok] = _hash_key(r_sig, num_clusters)
        del lr_mat

        channel_tables[8] = _bincount_channel_table(
            left_clusters[cur], nxt, num_clusters, vocab_size, top_k
        )
        channel_tables[9] = _bincount_channel_table(
            right_clusters[cur], nxt, num_clusters, vocab_size, top_k
        )

        # Channels 10 & 11: positive PMI across windows 4 and 8
        uni_probs = unigram_vec.astype(np.float64) / float(total_tokens)
        tok_hashes = _hash_key_np([np.arange(vocab_size, dtype=np.int64)], num_buckets)
        bucket_probs_uni = np.bincount(
            tok_hashes, weights=uni_probs, minlength=num_buckets
        ).astype(np.float64)
        k_pair_or_uni_all = np.where(
            pos_in_seq >= 1,
            _hash_key_np([tok_p1, flat_all], num_buckets),
            _hash_key_np([flat_all], num_buckets),
        )
        bucket_probs_pair = np.bincount(
            k_pair_or_uni_all, minlength=num_buckets
        ).astype(np.float64) / float(total_tokens)

        w4_keys: list[np.ndarray] = []
        w4_tgts: list[np.ndarray] = []
        w8_keys: list[np.ndarray] = []
        w8_tgts: list[np.ndarray] = []
        all_k1 = _hash_key_np([flat_all], num_buckets)
        for d in range(1, 9):
            if d >= total_tokens:
                break
            valid_d = seq_ids[:-d] == seq_ids[d:]
            if not np.any(valid_d):
                continue
            tgts_d = flat_all[d:][valid_d]
            if d <= 4:
                w4_keys.append(all_k1[:-d][valid_d])
                w4_tgts.append(tgts_d)
            w8_keys.append(k_pair_or_uni_all[:-d][valid_d])
            w8_tgts.append(tgts_d)

        channel_tables[10] = (
            _pmi_channel_table(
                np.concatenate(w4_keys),
                np.concatenate(w4_tgts),
                bucket_probs_uni,
                uni_probs,
                num_buckets,
                vocab_size,
                top_k,
            )
            if w4_keys
            else {}
        )
        channel_tables[11] = (
            _pmi_channel_table(
                np.concatenate(w8_keys),
                np.concatenate(w8_tgts),
                bucket_probs_pair,
                uni_probs,
                num_buckets,
                vocab_size,
                top_k,
            )
            if w8_keys
            else {}
        )

        # Channel 12: syntactic_shape; Channel 13: factual_pattern
        channel_tables[12] = _bincount_channel_table(
            shape_buckets[cur], nxt, 8, vocab_size, top_k
        )
        k13 = k_pair_or_uni_all[tr_idx] if tr_idx.size else np.zeros((0,), dtype=np.int64)
        channel_tables[13] = _bincount_channel_table(k13, nxt, num_buckets, vocab_size, top_k)

        return WTableBank(
            vocab_size=vocab_size,
            top_k=top_k,
            num_buckets=num_buckets,
            source_sha256=source_sha256,
            tokenizer_sha256=tokenizer_sha256,
            split="train",
            unigram_ids=uni_ids,
            unigram_scores=uni_scores,
            channel_tables=channel_tables,
            token_shape_buckets=shape_buckets,
            left_synonym_clusters=left_clusters,
            right_synonym_clusters=right_clusters,
            metadata={
                "total_train_tokens": total_tokens,
                "train_sequences": len(token_sequences),
                "channel_names": list(CHANNEL_NAMES),
            },
        )

    # Sparse fallback for huge custom vocab_size / num_buckets
    unigram_counts: Counter[int] = Counter(flat_all.tolist())
    channel_counters: list[dict[int, Counter[int]]] = [
        defaultdict(Counter) for _ in range(STATIC_CHANNEL_COUNT)
    ]
    left_context_counts: dict[int, Counter[int]] = defaultdict(Counter)
    right_context_counts: dict[int, Counter[int]] = defaultdict(Counter)
    cooc_4: dict[int, Counter[int]] = defaultdict(Counter)
    cooc_8: dict[tuple[int, ...], Counter[int]] = defaultdict(Counter)

    for seq in token_sequences:
        for t, tok in enumerate(seq):
            if t + 1 < len(seq):
                nxt = seq[t + 1]
                left_context_counts[nxt][tok] += 1
                right_context_counts[tok][nxt] += 1
                channel_counters[1][_hash_key((tok,), num_buckets)][nxt] += 1
                if t >= 1:
                    k2 = _hash_key((seq[t - 1], tok), num_buckets)
                    channel_counters[2][k2][nxt] += 1
                    channel_counters[13][k2][nxt] += 1
                else:
                    channel_counters[13][_hash_key((tok,), num_buckets)][nxt] += 1
                if t >= 2:
                    channel_counters[3][
                        _hash_key((seq[t - 2], seq[t - 1], tok), num_buckets)
                    ][nxt] += 1
                    channel_counters[5][_hash_key((seq[t - 2], tok), num_buckets)][nxt] += 1
                if t >= 3:
                    channel_counters[4][
                        _hash_key((seq[t - 3], seq[t - 2], seq[t - 1], tok), num_buckets)
                    ][nxt] += 1
                    channel_counters[6][_hash_key((seq[t - 3], tok), num_buckets)][nxt] += 1
                    channel_counters[7][_hash_key((seq[t - 3], seq[t - 1]), num_buckets)][
                        nxt
                    ] += 1
                channel_counters[12][int(shape_buckets[tok % vocab_size])][nxt] += 1

            for d in range(1, 5):
                if t + d < len(seq):
                    cooc_4[tok][seq[t + d]] += 1
            src_k = (seq[t - 1], tok) if t >= 1 else (tok,)
            for d in range(1, 9):
                if t + d < len(seq):
                    cooc_8[src_k][seq[t + d]] += 1

    left_clusters = np.zeros(vocab_size, dtype=np.int64)
    right_clusters = np.zeros(vocab_size, dtype=np.int64)
    for tok in range(vocab_size):
        l_sig = tuple(w for w, _ in left_context_counts[tok].most_common(3))
        r_sig = tuple(w for w, _ in right_context_counts[tok].most_common(3))
        left_clusters[tok] = _hash_key(l_sig or (tok,), num_clusters)
        right_clusters[tok] = _hash_key(r_sig or (tok,), num_clusters)

    for seq in token_sequences:
        for t in range(len(seq) - 1):
            tok, nxt = seq[t], seq[t + 1]
            channel_counters[8][int(left_clusters[tok % vocab_size])][nxt] += 1
            channel_counters[9][int(right_clusters[tok % vocab_size])][nxt] += 1

    for src_tok, targets in cooc_4.items():
        p_src = unigram_counts[src_tok] / total_tokens
        key = _hash_key((src_tok,), num_buckets)
        pmi_scored: list[tuple[int, float]] = []
        cooc_total = max(1, sum(targets.values()))
        for tgt_tok, cnt in targets.items():
            p_tgt = max(unigram_counts[tgt_tok] / total_tokens, 1e-9)
            p_joint = cnt / cooc_total
            pmi = math.log(max(p_joint / max(p_src * p_tgt, 1e-12), 1e-9))
            if pmi > 0.0:
                pmi_scored.append((tgt_tok, min(0.0, -4.0 + pmi)))
        pmi_scored.sort(key=lambda item: (-item[1], item[0]))
        if pmi_scored:
            channel_counters[10][key].update({t: 1 for t, _ in pmi_scored[:top_k]})

    for src_tuple, targets in cooc_8.items():
        p_src = unigram_counts[src_tuple[-1]] / total_tokens
        key = _hash_key(src_tuple, num_buckets)
        pmi_scored = []
        cooc_total = max(1, sum(targets.values()))
        for tgt_tok, cnt in targets.items():
            p_tgt = max(unigram_counts[tgt_tok] / total_tokens, 1e-9)
            p_joint = cnt / cooc_total
            pmi = math.log(max(p_joint / max(p_src * p_tgt, 1e-12), 1e-9))
            if pmi > 0.0:
                pmi_scored.append((tgt_tok, min(0.0, -4.0 + pmi)))
        pmi_scored.sort(key=lambda item: (-item[1], item[0]))
        if pmi_scored:
            channel_counters[11][key].update({t: 1 for t, _ in pmi_scored[:top_k]})

    channel_tables = [{}]
    for ch_idx in range(1, STATIC_CHANNEL_COUNT):
        table: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for key, counts in channel_counters[ch_idx].items():
            table[key] = _entries_to_arrays(_top_k_from_counts(counts, top_k), top_k)
        channel_tables.append(table)

    return WTableBank(
        vocab_size=vocab_size,
        top_k=top_k,
        num_buckets=num_buckets,
        source_sha256=source_sha256,
        tokenizer_sha256=tokenizer_sha256,
        split="train",
        unigram_ids=uni_ids,
        unigram_scores=uni_scores,
        channel_tables=channel_tables,
        token_shape_buckets=shape_buckets,
        left_synonym_clusters=left_clusters,
        right_synonym_clusters=right_clusters,
        metadata={
            "total_train_tokens": total_tokens,
            "train_sequences": len(token_sequences),
            "channel_names": list(CHANNEL_NAMES),
        },
    )


def compile_wtable_from_manifest(
    manifest_path: Path,
    tokenizer_path: Path,
    output_dir: Path,
    *,
    split: str = "train",
    max_records: int | None = None,
    top_k: int = 8,
    num_buckets: int = 4096,
) -> dict[str, Any]:
    """Compile wtable-lm tables from a governed dataset manifest TRAIN split."""
    if split != "train":
        raise WTableGovernanceError(
            f"wtable compilation is strictly restricted to TRAIN split, got {split!r}"
        )
    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise WTableGovernanceError("manifest must be a YAML mapping")

    root = manifest_path.resolve().parents[2]
    if "processed" in manifest and "train" in manifest["processed"]:
        train_info = manifest["processed"]["train"]
    elif "splits" in manifest and "train" in manifest["splits"]:
        train_info = manifest["splits"]["train"]
    else:
        raise WTableGovernanceError("manifest does not declare a train split")

    train_path = _repo_path(root, train_info["path"], "wtable train")
    if sha256_file(train_path) != train_info["sha256"]:
        raise WTableGovernanceError("train split SHA-256 verification failed")

    from tokenizers import Tokenizer

    tok_obj = Tokenizer.from_file(str(tokenizer_path))
    vocab_dict = tok_obj.get_vocab()
    vocab_size = len(vocab_dict)
    pieces = [""] * vocab_size
    for piece, idx in vocab_dict.items():
        if 0 <= idx < vocab_size:
            pieces[idx] = piece

    sequences: list[list[int]] = []
    with train_path.open(encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            text = record.get("text") or record.get("prompt", "")
            ids = tok_obj.encode(str(text)).ids
            if ids:
                sequences.append(ids)
            if max_records is not None and len(sequences) >= max_records:
                break

    bank = compile_wtable_from_token_sequences(
        sequences,
        vocab_size=vocab_size,
        vocab_pieces=pieces,
        split="train",
        source_sha256=train_info["sha256"],
        tokenizer_sha256=sha256_file(tokenizer_path),
        top_k=top_k,
        num_buckets=num_buckets,
    )
    return save_wtable_bank(bank, output_dir)


def save_wtable_bank(bank: WTableBank, output_dir: Path) -> dict[str, Any]:
    """Serialize WTableBank with deterministic manifest and SHA-256 checksum."""
    if bank.split != "train":
        raise WTableGovernanceError("only TRAIN-compiled wtable banks may be saved")
    output_dir.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {
        "unigram_ids": bank.unigram_ids,
        "unigram_scores": bank.unigram_scores,
        "token_shape_buckets": bank.token_shape_buckets,
        "left_synonym_clusters": bank.left_synonym_clusters,
        "right_synonym_clusters": bank.right_synonym_clusters,
    }
    for ch_idx in range(1, STATIC_CHANNEL_COUNT):
        table = bank.channel_tables[ch_idx]
        if table:
            sorted_keys = sorted(table)
            arrays[f"ch{ch_idx}_keys"] = np.array(sorted_keys, dtype=np.int64)
            arrays[f"ch{ch_idx}_ids"] = np.stack([table[k][0] for k in sorted_keys], axis=0)
            arrays[f"ch{ch_idx}_scores"] = np.stack(
                [table[k][1] for k in sorted_keys], axis=0
            )
        else:
            arrays[f"ch{ch_idx}_keys"] = np.zeros((0,), dtype=np.int64)
            arrays[f"ch{ch_idx}_ids"] = np.zeros((0, bank.top_k), dtype=np.int64)
            arrays[f"ch{ch_idx}_scores"] = np.zeros((0, bank.top_k), dtype=np.float32)

    table_path = output_dir / "tables.npz"
    np.savez_compressed(table_path, **arrays)
    table_sha = sha256_file(table_path)
    manifest = {
        "schema_version": "1.0",
        "split": bank.split,
        "vocab_size": bank.vocab_size,
        "top_k": bank.top_k,
        "num_buckets": bank.num_buckets,
        "source_sha256": bank.source_sha256,
        "tokenizer_sha256": bank.tokenizer_sha256,
        "channel_names": list(CHANNEL_NAMES),
        "table_file": table_path.name,
        "table_sha256": table_sha,
        "bytes_total": table_path.stat().st_size,
        "metadata": bank.metadata,
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    manifest["manifest_sha256"] = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    manifest["output_dir"] = str(output_dir)
    return manifest


def load_wtable_bank(output_dir: Path) -> WTableBank:
    """Verify SHA-256 manifest before loading a compiled WTableBank."""
    from pathlib import PurePosixPath

    manifest_path = output_dir / "manifest.json"
    if not manifest_path.is_file():
        raise WTableGovernanceError(f"wtable manifest missing: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("split") != "train":
        raise WTableGovernanceError("refusing to load wtable compiled from non-TRAIN split")
    raw_table_file = manifest.get("table_file")
    if (
        not isinstance(raw_table_file, str)
        or not raw_table_file.strip()
        or "\x00" in raw_table_file
        or Path(raw_table_file).is_absolute()
        or ".." in PurePosixPath(raw_table_file).parts
        or PurePosixPath(raw_table_file).name != raw_table_file
    ):
        raise WTableGovernanceError(
            f"unsafe table_file path in wtable manifest: {raw_table_file!r}"
        )
    table_path = output_dir / raw_table_file
    if not table_path.is_file():
        raise WTableGovernanceError(f"wtable archive missing: {table_path}")
    actual_sha = sha256_file(table_path)
    if actual_sha != manifest["table_sha256"]:
        raise WTableGovernanceError(
            f"wtable SHA-256 mismatch: expected {manifest['table_sha256']}, got {actual_sha}"
        )

    channel_tables: list[dict[int, tuple[np.ndarray, np.ndarray]]] = [{}]
    with np.load(table_path, allow_pickle=False) as data:
        unigram_ids = data["unigram_ids"]
        unigram_scores = data["unigram_scores"]
        shape_buckets = data["token_shape_buckets"]
        left_clusters = data["left_synonym_clusters"]
        right_clusters = data["right_synonym_clusters"]
        for ch_idx in range(1, STATIC_CHANNEL_COUNT):
            keys = data[f"ch{ch_idx}_keys"]
            ids = data[f"ch{ch_idx}_ids"]
            scores = data[f"ch{ch_idx}_scores"]
            table = {
                int(k): (ids[idx], scores[idx]) for idx, k in enumerate(keys.tolist())
            }
            channel_tables.append(table)

    return WTableBank(
        vocab_size=int(manifest["vocab_size"]),
        top_k=int(manifest["top_k"]),
        num_buckets=int(manifest["num_buckets"]),
        source_sha256=str(manifest["source_sha256"]),
        tokenizer_sha256=str(manifest["tokenizer_sha256"]),
        split="train",
        unigram_ids=unigram_ids,
        unigram_scores=unigram_scores,
        channel_tables=channel_tables,
        token_shape_buckets=shape_buckets,
        left_synonym_clusters=left_clusters,
        right_synonym_clusters=right_clusters,
        metadata=dict(manifest.get("metadata", {})),
    )
