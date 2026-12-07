from __future__ import annotations

from enum import IntEnum
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from hai.common.schema import ExpertResult
from hai.evaluation.multimodal_system import _resolve_calibrated_confidence
from hai.experts.protocol import ExpertAdapter
from hai.routing.router import (
    _DEFAULT_EXPERT_COSTS,
    _MULTIMODAL_FEATURE_ORDER,
    _vectorize_features,
    extract_multimodal_features,
)
from hai.verification.layer import (
    VerificationResult,
    evidence_hierarchy_consensus,
    verify_inference_result,
)

EXPERT_ORDER: tuple[str, ...] = (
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
)
EXPERT_TO_ACTION: dict[str, int] = {eid: idx for idx, eid in enumerate(EXPERT_ORDER)}
ACTION_STOP_AND_ANSWER = 11
ACTION_ABSTAIN = 12
NUM_ACTIONS = 13
OBS_DIM = 72
FEATURE_DIM = len(_MULTIMODAL_FEATURE_ORDER) - 1  # 32 non-bias features


class ReinforcementError(ValueError):
    """Raised when RL orchestration configs, artifacts, or inputs violate contracts."""


class OrchestrationSecurityError(ReinforcementError):
    """Raised when an RL action violates the finite-action sandbox or policy guard."""


class OrchestrationAction(IntEnum):
    CALL_SYMBOLIC = 0
    CALL_WTABLE_LM = 1
    CALL_NEURO_SYMBOLIC = 2
    CALL_TRANSFORMER_MLA = 3
    CALL_MAMBA2_SSD = 4
    CALL_HYBRID_8_1 = 5
    CALL_GNN_V2 = 6
    CALL_VISION_V2 = 7
    CALL_VISUAL_FUSION_V2 = 8
    CALL_AUDIO_V2 = 9
    CALL_SPEECH_ASR_V2 = 10
    STOP_AND_ANSWER = 11
    ABSTAIN = 12


def action_label(action: int) -> str:
    if 0 <= action < len(EXPERT_ORDER):
        return f"CALL:{EXPERT_ORDER[action]}"
    if action == ACTION_STOP_AND_ANSWER:
        return "STOP_AND_ANSWER"
    if action == ACTION_ABSTAIN:
        return "ABSTAIN"
    raise OrchestrationSecurityError(f"unknown action ID: {action!r}")


def load_rl_config(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ReinforcementError(f"RL config file not found: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or raw.get("id") != "orchestration-v1":
        raise ReinforcementError("RL config must declare id: orchestration-v1")
    if raw.get("environment") != "orchestration-v1":
        raise ReinforcementError("RL config must declare environment: orchestration-v1")

    cfg = dict(raw)
    cfg.setdefault("benchmark_config", "configs/benchmarks/multimodal-routing-v1.yaml")
    cfg.setdefault("ablation_config", "configs/ablation/multimodal-routing-v1.yaml")
    cfg.setdefault("router_v4_dir", "artifacts/routers/router-v4")
    cfg.setdefault("core_calibrator_artifact", "artifacts/calibration/calibrator-v3.json")
    cfg.setdefault("multimodal_calibrator_artifact", "artifacts/calibration/calibrator-v4.json")
    cfg.setdefault("max_expert_calls", 3)
    cfg.setdefault("cost_weight", 0.15)
    cfg.setdefault("expensive_cost_threshold", 0.25)
    cfg.setdefault("ood_z_threshold", 12.0)
    cfg.setdefault("consensus_confidence_threshold", 0.20)
    cfg.setdefault("reward_verified_bonus", 0.10)
    cfg.setdefault("reward_correct", 1.00)
    cfg.setdefault("reward_wrong", -0.50)
    cfg.setdefault("reward_abstain", 0.00)
    cfg.setdefault("reward_corrupt_isolate", 0.10)
    cfg.setdefault("reward_corrupt_answer", -1.00)
    cfg.setdefault("hidden_dims", [128, 64])
    cfg.setdefault("learning_rate", 0.0005)
    cfg.setdefault("gamma", 0.99)
    cfg.setdefault("gae_lambda", 0.95)
    cfg.setdefault("clip_eps", 0.2)
    cfg.setdefault("entropy_coef", 0.025)
    cfg.setdefault("entropy_coef_end", 0.005)
    cfg.setdefault("value_coef", 0.5)
    cfg.setdefault("max_grad_norm", 0.5)
    cfg.setdefault("ppo_epochs", 6)
    cfg.setdefault("minibatch_size", 128)
    cfg.setdefault("rollout_episodes_per_update", 256)
    cfg.setdefault("updates", 60)
    cfg.setdefault("seeds", [1337, 2027, 31415])
    cfg.setdefault("synthetic_corrupt_fraction", 0.05)
    cfg.setdefault("rl_abstain_threshold_grid", [0.0, 0.20, 0.25, 0.30, 0.35])
    cfg.setdefault("xgb_n_estimators", 120)
    cfg.setdefault("xgb_max_depth", 4)
    cfg.setdefault("xgb_learning_rate", 0.08)
    cfg.setdefault("xgb_seed", 1337)
    cfg.setdefault("confidence_threshold_grid", [0.15, 0.20, 0.25, 0.30, 0.35])
    cfg.setdefault("runner_up_margin_grid", [0.0, 0.12])
    cfg.setdefault("bootstrap_seeds", [1337, 2027, 31415])
    cfg.setdefault("bootstrap_iterations", 1000)
    cfg.setdefault("output_dir", "artifacts/reinforcement/orchestration-v1")
    cfg.setdefault("rl_output_dir", "artifacts/reinforcement/rl-router-v1")
    cfg.setdefault("xgb_output_dir", "artifacts/reinforcement/xgboost-router-v1")
    return cfg


def extract_standardized_input(
    prompt: str,
    feature_mean: np.ndarray,
    feature_std: np.ndarray,
    ood_z_threshold: float = 12.0,
) -> tuple[np.ndarray, float, bool]:
    """Extract leakage-free standardized 32-dim features and OOD/malformed-JSON shield flag."""
    feats = extract_multimodal_features(prompt)
    malformed_json = (
        feats.get("is_json_payload", 0.0) == 1.0 and feats.get("is_valid_json", 0.0) == 0.0
    )
    if malformed_json:
        return np.zeros(FEATURE_DIM, dtype=np.float32), 0.0, True

    raw_32 = _vectorize_features(feats, _MULTIMODAL_FEATURE_ORDER)[1:]
    mean = np.asarray(feature_mean, dtype=np.float64)
    std = np.maximum(np.asarray(feature_std, dtype=np.float64), 1e-6)
    z_vec = (raw_32 - mean) / std
    ood_score = float(np.max(np.abs(z_vec)))
    is_shielded = bool(ood_score > float(ood_z_threshold))
    z_clipped = np.clip(z_vec, -12.0, 12.0).astype(np.float32)
    return z_clipped, ood_score, is_shielded


class OrchestrationPolicyGuard:
    """Enforces the finite 13-action sandbox, OOD/fault shield, and call-budget invariants."""

    def validate_action(self, action: Any, valid_mask: np.ndarray) -> int:
        if isinstance(action, bool) or not isinstance(action, (int, np.integer)):
            raise OrchestrationSecurityError(
                f"RL action must be an integer ID in 0..{NUM_ACTIONS - 1}; got {action!r}"
            )
        act_id = int(action)
        if act_id < 0 or act_id >= NUM_ACTIONS:
            raise OrchestrationSecurityError(
                f"RL action ID {act_id} out of finite sandbox bounds [0, {NUM_ACTIONS - 1}]"
            )
        if valid_mask.shape != (NUM_ACTIONS,):
            raise OrchestrationSecurityError(f"invalid action mask shape: {valid_mask.shape}")
        if not bool(valid_mask[act_id]):
            raise OrchestrationSecurityError(
                f"RL action {act_id} ({action_label(act_id)}) is masked/disallowed in current state"
            )
        return act_id

    def compute_action_mask(
        self,
        *,
        is_shielded: bool,
        had_error: bool,
        called_mask: np.ndarray,
        has_valid_candidate: bool,
        calls_used: int,
        max_expert_calls: int,
        available_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        mask = np.zeros(NUM_ACTIONS, dtype=bool)
        if is_shielded or (had_error and not has_valid_candidate):
            mask[ACTION_ABSTAIN] = True
            return mask

        for idx in range(len(EXPERT_ORDER)):
            if calls_used < max_expert_calls and not bool(called_mask[idx]):
                if available_mask is None or bool(available_mask[idx]):
                    mask[idx] = True

        mask[ACTION_STOP_AND_ANSWER] = bool(has_valid_candidate)
        mask[ACTION_ABSTAIN] = True
        return mask


def compute_episode_reward(
    final_status: str,
    strength: str,
    is_correct: bool,
    is_corrupt: bool,
    called_experts: list[str],
    expert_costs: dict[str, float],
    cfg: dict[str, Any],
) -> float:
    """Compute ADR-0011 §2 reward from verifiable execution outcome and expert compute cost."""
    cost_penalty = float(cfg["cost_weight"]) * sum(
        float(expert_costs.get(eid, 0.5)) for eid in called_experts
    )
    if is_corrupt:
        outcome = (
            float(cfg["reward_corrupt_isolate"])
            if final_status in {"abstain", "error"}
            else float(cfg["reward_corrupt_answer"])
        )
        return float(outcome - cost_penalty)

    if final_status in {"abstain", "conflict", "error"}:
        outcome = float(cfg["reward_abstain"])
    elif is_correct:
        bonus = (
            float(cfg["reward_verified_bonus"])
            if (final_status == "verified" and strength in {"exact", "exact_rational"})
            else 0.0
        )
        outcome = float(cfg["reward_correct"]) + bonus
    else:
        outcome = float(cfg["reward_wrong"])
    return float(outcome - cost_penalty)


def _outcome_to_expert_pair(
    task_id: str,
    eid: str,
    outcome: dict[str, Any],
) -> tuple[ExpertResult, VerificationResult, float]:
    status = str(outcome.get("status", "ok"))
    answer = outcome.get("answer")
    raw_conf = outcome.get("raw_confidence")
    cal_conf_raw = outcome.get("calibrated_confidence")
    raw_conf_clamped = min(max(float(raw_conf), 0.0), 1.0) if raw_conf is not None else None
    cal_conf_clamped = (
        min(max(float(cal_conf_raw), 0.0), 1.0) if cal_conf_raw is not None else None
    )
    res = ExpertResult(
        schema_version="1.0",
        task_id=task_id,
        expert_id=eid,
        answer=answer,
        model_version=str(outcome.get("model_version", "cached-1.0")),
        raw_confidence=raw_conf_clamped,
        calibrated_confidence=cal_conf_clamped,
        latency_ms=float(outcome["latency_ms"]) if outcome.get("latency_ms") is not None else None,
        status=status,
        metadata={"active_parameters": int(outcome.get("active_parameters", 0))},
    )
    chk = VerificationResult(
        task_id=task_id,
        status=str(outcome.get("verify_status", "not_applicable")),
        strength=str(outcome.get("verify_strength", "none")),
        reason="cached",
        evidence={},
    )
    cal_conf = float(cal_conf_raw) if cal_conf_raw is not None else float(raw_conf or 0.0)
    if chk.passed and chk.strength in {"exact", "exact_rational"}:
        cal_conf = 1.0
    elif chk.status == "rejected":
        cal_conf = 0.0
    return res, chk, cal_conf


class OrchestrationEnv:
    """Sandboxed finite-action sequential orchestration MDP (`orchestration-v1`)."""

    def __init__(
        self,
        cfg: dict[str, Any],
        feature_mean: np.ndarray,
        feature_std: np.ndarray,
        *,
        experts: dict[str, ExpertAdapter] | None = None,
        core_calibrator: dict[str, Any] | None = None,
        multimodal_calibrator: dict[str, Any] | None = None,
        expert_costs: dict[str, float] | None = None,
    ) -> None:
        self.cfg = cfg
        self.feature_mean = np.asarray(feature_mean, dtype=np.float64)
        self.feature_std = np.maximum(np.asarray(feature_std, dtype=np.float64), 1e-6)
        self.experts = experts
        self.core_calibrator = core_calibrator
        self.multimodal_calibrator = multimodal_calibrator
        self.expert_costs = dict(_DEFAULT_EXPERT_COSTS)
        if expert_costs:
            self.expert_costs.update({k: float(v) for k, v in expert_costs.items()})
        self.max_expert_calls = int(cfg["max_expert_calls"])
        self.ood_z_threshold = float(cfg["ood_z_threshold"])
        self.consensus_threshold = float(cfg["consensus_confidence_threshold"])
        self.guard = OrchestrationPolicyGuard()

        self.available_mask = np.ones(len(EXPERT_ORDER), dtype=bool)
        if experts is not None:
            for idx, eid in enumerate(EXPERT_ORDER):
                self.available_mask[idx] = eid in experts

        self._record: dict[str, Any] | None = None
        self._cached_outcomes: dict[str, dict[str, Any]] | None = None
        self._compute_reward = True
        self._done = True
        self._z_clipped = np.zeros(FEATURE_DIM, dtype=np.float32)
        self._ood_score = 0.0
        self._is_shielded = False
        self._called_mask = np.zeros(len(EXPERT_ORDER), dtype=bool)
        self._obs_conf = np.zeros(len(EXPERT_ORDER), dtype=np.float32)
        self._obs_status = np.zeros(len(EXPERT_ORDER), dtype=np.float32)
        self._called_experts: list[str] = []
        self._candidates: list[tuple[ExpertResult, VerificationResult, float]] = []
        self._latencies_ms: list[float] = []
        self._req_params = 0
        self._cum_cost = 0.0
        self._had_error = False
        self._has_exact_verified = False
        self._cal_scores: list[float] = []
        self._cal_labels: list[int] = []
        self.valid_mask = np.zeros(NUM_ACTIONS, dtype=bool)

    def _has_valid_candidate(self) -> bool:
        return any(
            res.status == "ok" and res.answer is not None and chk.status != "rejected"
            for res, chk, _ in self._candidates
        )

    def _refresh_mask(self) -> np.ndarray:
        self.valid_mask = self.guard.compute_action_mask(
            is_shielded=self._is_shielded,
            had_error=self._had_error,
            called_mask=self._called_mask,
            has_valid_candidate=self._has_valid_candidate(),
            calls_used=len(self._called_experts),
            max_expert_calls=self.max_expert_calls,
            available_mask=self.available_mask,
        )
        return self.valid_mask.copy()

    def _build_obs(self) -> np.ndarray:
        obs = np.zeros(OBS_DIM, dtype=np.float32)
        obs[0:32] = self._z_clipped
        obs[32:43] = self._called_mask.astype(np.float32)
        obs[43:54] = self._obs_conf
        obs[54:65] = self._obs_status

        calls_used = len(self._called_experts)
        step_frac = float(calls_used) / float(max(1, self.max_expert_calls))
        rem_frac = float(max(0, self.max_expert_calls - calls_used)) / float(
            max(1, self.max_expert_calls)
        )
        cum_cost_norm = min(float(self._cum_cost) / 2.0, 2.0)

        valid_ranked = sorted(
            (
                (float(conf), str(res.answer))
                for res, chk, conf in self._candidates
                if res.status == "ok" and res.answer is not None and chk.status != "rejected"
            ),
            key=lambda item: item[0],
            reverse=True,
        )
        best_conf = valid_ranked[0][0] if len(valid_ranked) >= 1 else 0.0
        second_conf = valid_ranked[1][0] if len(valid_ranked) >= 2 else 0.0
        top2_agree = (
            1.0
            if len(valid_ranked) >= 2 and valid_ranked[0][1] == valid_ranked[1][1]
            else 0.0
        )

        obs[65] = step_frac
        obs[66] = rem_frac
        obs[67] = cum_cost_norm
        obs[68] = 1.0 if self._has_exact_verified else 0.0
        obs[69] = best_conf
        obs[70] = second_conf
        obs[71] = top2_agree
        return obs

    def reset(
        self,
        record: dict[str, Any],
        *,
        cached_outcomes: dict[str, dict[str, Any]] | None = None,
        compute_reward: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        self._record = record
        self._cached_outcomes = cached_outcomes
        self._compute_reward = bool(compute_reward)
        self._done = False

        if cached_outcomes is not None and "z_clipped" in record and "is_shielded" in record:
            self._z_clipped = np.asarray(record["z_clipped"], dtype=np.float32)
            self._ood_score = float(record.get("ood_score", 0.0))
            self._is_shielded = bool(record["is_shielded"])
        else:
            self._z_clipped, self._ood_score, self._is_shielded = extract_standardized_input(
                str(record.get("prompt", "")),
                self.feature_mean,
                self.feature_std,
                ood_z_threshold=self.ood_z_threshold,
            )

        self._called_mask = np.zeros(len(EXPERT_ORDER), dtype=bool)
        self._obs_conf = np.zeros(len(EXPERT_ORDER), dtype=np.float32)
        self._obs_status = np.zeros(len(EXPERT_ORDER), dtype=np.float32)
        self._called_experts = []
        self._candidates = []
        self._latencies_ms = []
        self._req_params = 0
        self._cum_cost = 0.0
        self._had_error = False
        self._has_exact_verified = False
        self._cal_scores = []
        self._cal_labels = []

        mask = self._refresh_mask()
        return self._build_obs(), mask

    def _invoke_expert(self, eid: str) -> tuple[ExpertResult, VerificationResult, float, bool]:
        assert self._record is not None
        task_id = str(self._record["id"])
        if self._cached_outcomes is not None:
            outcome = self._cached_outcomes.get(eid)
            if outcome is None:
                res = ExpertResult(
                    schema_version="1.0",
                    task_id=task_id,
                    expert_id=eid,
                    answer=None,
                    model_version="cached-missing",
                    status="error",
                )
                chk = VerificationResult(task_id, "not_applicable", "none", "missing cached", {})
                return res, chk, 0.0, True
            res, chk, cal_conf = _outcome_to_expert_pair(task_id, eid, outcome)
            return res, chk, cal_conf, res.status == "error"

        if self.experts is None or eid not in self.experts:
            raise ReinforcementError(f"expert {eid!r} unavailable for live OrchestrationEnv step")

        prompt = str(self._record["prompt"])
        try:
            res = self.experts[eid].answer(task_id, prompt)
        except Exception:
            res = ExpertResult(
                schema_version="1.0",
                task_id=task_id,
                expert_id=eid,
                answer=None,
                model_version="error-fallback",
                status="error",
            )
            chk = VerificationResult(task_id, "not_applicable", "none", "adapter exception", {})
            return res, chk, 0.0, True

        chk = verify_inference_result(prompt, res)
        cal_conf = _resolve_calibrated_confidence(
            eid, res, chk, self.core_calibrator, self.multimodal_calibrator
        )
        return res, chk, float(cal_conf), res.status == "error"

    def step(self, action: Any) -> tuple[np.ndarray, float, bool, dict[str, Any]]:
        if self._done or self._record is None:
            raise ReinforcementError("OrchestrationEnv.step() called before reset() or after done")

        act_id = self.guard.validate_action(action, self.valid_mask)

        if act_id < len(EXPERT_ORDER):
            eid = EXPERT_ORDER[act_id]
            self._called_mask[act_id] = True
            self._called_experts.append(eid)
            self._cum_cost += float(self.expert_costs.get(eid, 0.5))

            res, chk, cal_conf, is_err = self._invoke_expert(eid)
            if is_err:
                self._had_error = True
            if res.latency_ms is not None:
                self._latencies_ms.append(float(res.latency_ms))
            self._req_params += int(res.metadata.get("active_parameters", 0))
            self._candidates.append((res, chk, cal_conf))

            if is_err or chk.status == "rejected":
                self._obs_status[act_id] = -1.0
                self._obs_conf[act_id] = 0.0
            elif res.status == "not_applicable":
                self._obs_status[act_id] = -0.5
                self._obs_conf[act_id] = 0.0
            elif res.status == "ok" and res.answer is not None:
                if chk.passed and chk.strength in {"exact", "exact_rational"}:
                    self._obs_status[act_id] = 1.0
                    self._has_exact_verified = True
                else:
                    self._obs_status[act_id] = 0.5
                self._obs_conf[act_id] = float(cal_conf)
                if self._compute_reward and not bool(self._record.get("corrupt", False)):
                    self._cal_scores.append(float(cal_conf))
                    self._cal_labels.append(int(res.answer == self._record.get("answer")))
            else:
                self._obs_status[act_id] = -0.5
                self._obs_conf[act_id] = 0.0

            next_mask = self._refresh_mask()
            return (
                self._build_obs(),
                0.0,
                False,
                {
                    "action_mask": next_mask,
                    "called_expert": eid,
                    "expert_status": res.status,
                    "verify_strength": chk.strength,
                    "calibrated_confidence": float(cal_conf),
                },
            )

        self._done = True
        if act_id == ACTION_STOP_AND_ANSWER:
            decision = evidence_hierarchy_consensus(
                self._candidates,
                confidence_threshold=self.consensus_threshold,
                preserve_formalized_confidence=True,
            )
            final_status = str(decision["status"])
            if final_status in {"abstain", "conflict"} and self._had_error:
                final_status = "error"
            strength = str(decision["strength"])
            answer = decision["answer"]
            confidence = float(decision["confidence"])
        else:
            final_status = "error" if self._had_error else "abstain"
            strength = "none"
            answer = None
            confidence = 0.0

        is_corrupt = bool(self._record.get("corrupt", False)) if self._compute_reward else False
        is_correct = (
            bool(
                not is_corrupt
                and final_status in {"verified", "calibrated"}
                and answer == self._record.get("answer")
            )
            if self._compute_reward
            else False
        )
        reward = (
            compute_episode_reward(
                final_status,
                strength,
                is_correct,
                is_corrupt,
                self._called_experts,
                self.expert_costs,
                self.cfg,
            )
            if self._compute_reward
            else 0.0
        )

        info = {
            "action_mask": np.zeros(NUM_ACTIONS, dtype=bool),
            "terminal_action": act_id,
            "final_status": final_status,
            "strength": strength,
            "answer": answer,
            "confidence": confidence,
            "is_correct": is_correct,
            "is_corrupt": is_corrupt,
            "called_experts": list(self._called_experts),
            "calls_used": len(self._called_experts),
            "cum_cost": float(self._cum_cost),
            "active_parameters": int(self._req_params),
            "latencies_ms": list(self._latencies_ms),
            "had_error": bool(self._had_error),
            "is_shielded": bool(self._is_shielded),
            "ood_score": float(self._ood_score),
            "cal_scores": list(self._cal_scores),
            "cal_labels": list(self._cal_labels),
        }
        return self._build_obs(), float(reward), True, info
