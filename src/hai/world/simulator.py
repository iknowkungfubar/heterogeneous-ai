from __future__ import annotations

import json
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from hai.calibration.engine import apply_calibrator_score, load_calibrator_artifact
from hai.common.checkpoints import verify_and_load_checkpoint
from hai.common.schema import EvidenceRef, ExpertResult
from hai.world.gridworld import resolve_action, validate_state_invariants
from hai.world.model import (
    GridWorldTransitionNet,
    LatentJEPAWorldModel,
    WorldModelError,
    build_world_model,
    rollout_torch_model,
)
from hai.world.rollouts import SIMULATION_PROVENANCE, SIMULATION_SOURCE_TYPE


@dataclass(slots=True)
class SimulationStep:
    """Single predicted transition tagged strictly as simulation (never observation)."""

    next_state: np.ndarray
    reward: float
    done: bool
    raw_confidence: float
    calibrated_confidence: float
    model_version: str
    checkpoint_sha256: str
    provenance: str = SIMULATION_PROVENANCE
    source_type: str = SIMULATION_SOURCE_TYPE

    def __post_init__(self) -> None:
        if self.provenance != SIMULATION_PROVENANCE:
            raise WorldModelError(
                f"SimulationStep provenance must be {SIMULATION_PROVENANCE!r}"
            )
        if self.source_type != SIMULATION_SOURCE_TYPE:
            raise WorldModelError(
                f"SimulationStep source_type must be {SIMULATION_SOURCE_TYPE!r}"
            )


@dataclass(slots=True)
class SimulationRollout:
    """Multi-horizon predicted rollout tagged strictly as simulation for P27 planners."""

    states: np.ndarray
    rewards: np.ndarray
    dones: np.ndarray
    raw_confidences: np.ndarray
    calibrated_confidences: np.ndarray
    model_version: str
    checkpoint_sha256: str
    provenance: str = SIMULATION_PROVENANCE
    source_type: str = SIMULATION_SOURCE_TYPE

    def __post_init__(self) -> None:
        if self.provenance != SIMULATION_PROVENANCE:
            raise WorldModelError(
                f"SimulationRollout provenance must be {SIMULATION_PROVENANCE!r}"
            )
        if self.source_type != SIMULATION_SOURCE_TYPE:
            raise WorldModelError(
                f"SimulationRollout source_type must be {SIMULATION_SOURCE_TYPE!r}"
            )


class WorldModelSimulator:
    """Checksum-verified neural GridWorld simulator exposing step() and rollout() for P27."""

    def __init__(
        self,
        model: GridWorldTransitionNet | LatentJEPAWorldModel,
        *,
        config: dict[str, Any],
        checkpoint_sha256: str,
        calibrator: dict[str, Any] | None = None,
        calibrator_sha256: str | None = None,
        dataset_manifest_sha256: str | None = None,
        device: torch.device | None = None,
    ) -> None:
        self.model = model
        self.config = config
        self.model_version = str(config.get("id", "world-model-v1"))
        self.architecture = str(config.get("architecture", "gridworld_transition_cnn"))
        self.parameter_count = model.parameter_count()
        self.checkpoint_sha256 = checkpoint_sha256
        self.calibrator = calibrator
        self.calibrator_sha256 = calibrator_sha256
        self.dataset_manifest_sha256 = dataset_manifest_sha256
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.model.eval()

    @classmethod
    def load(
        cls,
        artifact_dir: Path,
        *,
        expected_sha256: str | None = None,
        device: str | torch.device | None = None,
    ) -> WorldModelSimulator:
        checkpoint_path = artifact_dir / "checkpoint.pt"
        payload = verify_and_load_checkpoint(
            checkpoint_path,
            expected_sha256=expected_sha256,
            map_location="cpu",
            require_checksum=True,
        )
        config = payload.get("config")
        if not isinstance(config, dict):
            raise WorldModelError(f"checkpoint {checkpoint_path} missing config dictionary")

        sidecar = checkpoint_path.with_suffix(".pt.sha256")
        ckpt_sha = sidecar.read_text(encoding="utf-8").strip().split()[0].lower()

        model = build_world_model(config)
        model.load_state_dict(payload["state_dict"])

        calibrator = None
        cal_sha = None
        cal_path = artifact_dir / "calibrator.json"
        if cal_path.is_file():
            calibrator = load_calibrator_artifact(cal_path)
            cal_sha = (
                cal_path.with_suffix(".json.sha256")
                .read_text(encoding="utf-8")
                .strip()
                .split()[0]
                .lower()
            )

        target_device = (
            torch.device(device)
            if device is not None
            else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
        return cls(
            model,
            config=config,
            checkpoint_sha256=ckpt_sha,
            calibrator=calibrator,
            calibrator_sha256=cal_sha,
            dataset_manifest_sha256=payload.get("dataset_manifest_sha256"),
            device=target_device,
        )

    def _calibrate_array(self, raw_scores: np.ndarray) -> np.ndarray:
        if self.calibrator is None:
            return raw_scores.astype(np.float32, copy=True)
        flat = [
            float(
                apply_calibrator_score(
                    self.calibrator, float(val), expert_id=self.model_version
                )
            )
            for val in raw_scores.reshape(-1).tolist()
        ]
        return np.asarray(flat, dtype=np.float32).reshape(raw_scores.shape)

    def rollout_batch(
        self, initial_states: np.ndarray, actions: np.ndarray, *, batch_size: int = 256
    ) -> dict[str, Any]:
        out = rollout_torch_model(
            self.model,
            initial_states,
            actions,
            self.device,
            batch_size=batch_size,
        )
        cal_conf = self._calibrate_array(out["raw_confidences"])
        return {
            **out,
            "calibrated_confidences": cal_conf,
            "provenance": SIMULATION_PROVENANCE,
            "source_type": SIMULATION_SOURCE_TYPE,
            "model_version": self.model_version,
            "checkpoint_sha256": self.checkpoint_sha256,
        }

    def rollout(self, state: np.ndarray, actions: Sequence[int | str]) -> SimulationRollout:
        ok, errs = validate_state_invariants(state)
        if not ok:
            raise WorldModelError(f"invalid input state for simulation rollout: {errs}")
        action_ids = [resolve_action(a) for a in actions]
        if not action_ids:
            raise WorldModelError("actions sequence must be non-empty")

        init = np.asarray(state, dtype=np.uint8)[None, ...]
        act_arr = np.asarray([action_ids], dtype=np.uint8)
        out = self.rollout_batch(init, act_arr, batch_size=1)
        return SimulationRollout(
            states=out["states"][0],
            rewards=out["rewards"][0],
            dones=out["dones"][0],
            raw_confidences=out["raw_confidences"][0],
            calibrated_confidences=out["calibrated_confidences"][0],
            model_version=self.model_version,
            checkpoint_sha256=self.checkpoint_sha256,
        )

    def step(self, state: np.ndarray, action: int | str) -> SimulationStep:
        roll = self.rollout(state, [action])
        return SimulationStep(
            next_state=roll.states[0],
            reward=float(roll.rewards[0]),
            done=bool(roll.dones[0]),
            raw_confidence=float(roll.raw_confidences[0]),
            calibrated_confidence=float(roll.calibrated_confidences[0]),
            model_version=self.model_version,
            checkpoint_sha256=self.checkpoint_sha256,
        )


class WorldModelExpert:
    """ExpertAdapter wrapper for world-model transition rollouts with strict simulation tags."""

    expert_id = "world-model-v1"

    def __init__(self, simulator: WorldModelSimulator | None = None) -> None:
        self.simulator = simulator
        self.model_version = simulator.model_version if simulator is not None else "world-model-v1"

    @classmethod
    def from_checkpoint(
        cls, artifact_dir: Path, *, expected_sha256: str | None = None
    ) -> WorldModelExpert:
        sim = WorldModelSimulator.load(artifact_dir, expected_sha256=expected_sha256)
        return cls(sim)

    def answer(self, task_id: str, prompt: str) -> ExpertResult:
        started = time.perf_counter()
        stripped = prompt.strip()
        if not stripped.startswith("{"):
            return ExpertResult(
                schema_version="1.0",
                task_id=task_id,
                expert_id=self.expert_id,
                answer=None,
                model_version=self.model_version,
                status="not_applicable",
                latency_ms=(time.perf_counter() - started) * 1000.0,
                evidence=[
                    EvidenceRef(
                        kind="not_applicable",
                        source_id=self.model_version,
                        detail={"reason": "prompt is not a GridWorld simulation JSON payload"},
                    )
                ],
                metadata={
                    "provenance": SIMULATION_PROVENANCE,
                    "source_type": SIMULATION_SOURCE_TYPE,
                },
            )
        try:
            payload = json.loads(stripped)
        except json.JSONDecodeError as exc:
            return ExpertResult(
                schema_version="1.0",
                task_id=task_id,
                expert_id=self.expert_id,
                answer=None,
                model_version=self.model_version,
                status="error",
                latency_ms=(time.perf_counter() - started) * 1000.0,
                evidence=[
                    EvidenceRef(
                        kind="error",
                        source_id=self.model_version,
                        detail={"error": f"malformed JSON payload: {exc}"},
                    )
                ],
                metadata={
                    "provenance": SIMULATION_PROVENANCE,
                    "source_type": SIMULATION_SOURCE_TYPE,
                },
            )
        if not isinstance(payload, dict) or "state" not in payload or (
            "action" not in payload and "actions" not in payload
        ):
            return ExpertResult(
                schema_version="1.0",
                task_id=task_id,
                expert_id=self.expert_id,
                answer=None,
                model_version=self.model_version,
                status="not_applicable",
                latency_ms=(time.perf_counter() - started) * 1000.0,
                evidence=[
                    EvidenceRef(
                        kind="not_applicable",
                        source_id=self.model_version,
                        detail={"reason": "missing GridWorld 'state' and 'action'/'actions' keys"},
                    )
                ],
                metadata={
                    "provenance": SIMULATION_PROVENANCE,
                    "source_type": SIMULATION_SOURCE_TYPE,
                },
            )
        if self.simulator is None:
            return ExpertResult(
                schema_version="1.0",
                task_id=task_id,
                expert_id=self.expert_id,
                answer=None,
                model_version=self.model_version,
                status="not_applicable",
                latency_ms=(time.perf_counter() - started) * 1000.0,
                evidence=[
                    EvidenceRef(
                        kind="not_applicable",
                        source_id=self.model_version,
                        detail={"reason": "world-model checkpoint not loaded"},
                    )
                ],
                metadata={
                    "provenance": SIMULATION_PROVENANCE,
                    "source_type": SIMULATION_SOURCE_TYPE,
                },
            )
        try:
            state = np.asarray(payload["state"], dtype=np.uint8)
            actions = (
                list(payload["actions"])
                if "actions" in payload
                else [payload["action"]]
            )
            roll = self.simulator.rollout(state, actions)
        except (WorldModelError, TypeError, ValueError) as exc:
            return ExpertResult(
                schema_version="1.0",
                task_id=task_id,
                expert_id=self.expert_id,
                answer=None,
                model_version=self.model_version,
                status="error",
                latency_ms=(time.perf_counter() - started) * 1000.0,
                evidence=[
                    EvidenceRef(
                        kind="error",
                        source_id=self.model_version,
                        detail={"error": str(exc)},
                    )
                ],
                metadata={
                    "provenance": SIMULATION_PROVENANCE,
                    "source_type": SIMULATION_SOURCE_TYPE,
                },
            )

        last_idx = -1
        ans = json.dumps(
            {
                "provenance": SIMULATION_PROVENANCE,
                "source_type": SIMULATION_SOURCE_TYPE,
                "next_state": roll.states[last_idx].tolist(),
                "reward": float(roll.rewards[last_idx]),
                "done": bool(roll.dones[last_idx]),
                "horizon": int(roll.states.shape[0]),
            },
            sort_keys=True,
        )
        raw_c = float(np.clip(roll.raw_confidences[last_idx], 0.0, 1.0))
        cal_c = float(np.clip(roll.calibrated_confidences[last_idx], 0.0, 1.0))
        return ExpertResult(
            schema_version="1.0",
            task_id=task_id,
            expert_id=self.expert_id,
            answer=ans,
            model_version=self.model_version,
            raw_score=raw_c,
            raw_confidence=raw_c,
            calibrated_confidence=cal_c,
            verified=False,
            verification_type=None,
            latency_ms=(time.perf_counter() - started) * 1000.0,
            status="ok",
            evidence=[
                EvidenceRef(
                    kind=SIMULATION_PROVENANCE,
                    source_id=self.model_version,
                    detail={
                        "provenance": SIMULATION_PROVENANCE,
                        "source_type": SIMULATION_SOURCE_TYPE,
                        "checkpoint_sha256": roll.checkpoint_sha256,
                        "horizon": int(roll.states.shape[0]),
                    },
                )
            ],
            metadata={
                "provenance": SIMULATION_PROVENANCE,
                "source_type": SIMULATION_SOURCE_TYPE,
                "checkpoint_sha256": roll.checkpoint_sha256,
                "active_parameters": self.simulator.parameter_count,
            },
        )
