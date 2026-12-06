from __future__ import annotations

import heapq
import random
import time
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from hai.world.gridworld import (
    AGENT,
    BOX,
    GOAL,
    HAS_KEY,
    HAZARD,
    KEY,
    LOCKED_DOOR,
    GridWorldEnv,
    WorldDataError,
    resolve_action,
    step_state,
    validate_state_invariants,
)

EXACT_PROVENANCE = "exact_simulator"
EXACT_SOURCE_TYPE = "exact_gridworld_env"
SIMULATION_PROVENANCE = "simulation"
SIMULATION_SOURCE_TYPE = "world_model_prediction"

MOVE_ACTIONS: tuple[int, ...] = (1, 2, 3, 4)


class PlanningError(ValueError):
    """Raised when planning configs, inputs, simulators, or provenance contracts fail."""


@dataclass(slots=True)
class PlanResult:
    """Structured planning output separating exact simulator plans from world-model simulations."""

    planner: str
    status: str
    actions: list[int]
    path_length: int
    node_expansions: int
    elapsed_ms: float
    predicted_goal: bool
    predicted_confidence: float
    provenance: str
    source_type: str
    verified: bool
    checkpoint_sha256: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.status not in {"solved", "unsolved", "abstain"}:
            raise PlanningError(f"invalid PlanResult status: {self.status!r}")
        if self.provenance == SIMULATION_PROVENANCE:
            if self.source_type != SIMULATION_SOURCE_TYPE:
                raise PlanningError(
                    f"simulation PlanResult requires source_type={SIMULATION_SOURCE_TYPE!r}"
                )
            if self.verified is not False:
                raise PlanningError("world-model simulation plans must set verified=False")
        elif self.provenance == EXACT_PROVENANCE:
            if self.source_type != EXACT_SOURCE_TYPE:
                raise PlanningError(
                    f"exact PlanResult requires source_type={EXACT_SOURCE_TYPE!r}"
                )
        else:
            raise PlanningError(f"unknown PlanResult provenance: {self.provenance!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "planner": self.planner,
            "status": self.status,
            "actions": [int(a) for a in self.actions],
            "path_length": int(self.path_length),
            "node_expansions": int(self.node_expansions),
            "elapsed_ms": float(self.elapsed_ms),
            "predicted_goal": bool(self.predicted_goal),
            "predicted_confidence": float(self.predicted_confidence),
            "provenance": self.provenance,
            "source_type": self.source_type,
            "verified": bool(self.verified),
            "checkpoint_sha256": self.checkpoint_sha256,
            "metadata": dict(self.metadata),
        }


def compact_state_key(state: np.ndarray) -> tuple[Any, ...]:
    """Build canonical immutable state deduplication key for fixed-wall GridWorld maps."""
    arr = np.asarray(state, dtype=np.uint8)
    agent_coords = np.argwhere(arr[AGENT] > 0)
    agent_rc = (
        (int(agent_coords[0, 0]), int(agent_coords[0, 1])) if len(agent_coords) == 1 else (-1, -1)
    )
    has_key = int(arr[HAS_KEY, 0, 0] != 0)
    key_coords = tuple((int(pt[0]), int(pt[1])) for pt in np.argwhere(arr[KEY] > 0))
    door_coords = tuple((int(pt[0]), int(pt[1])) for pt in np.argwhere(arr[LOCKED_DOOR] > 0))
    box_coords = tuple((int(pt[0]), int(pt[1])) for pt in np.argwhere(arr[BOX] > 0))
    return (agent_rc, has_key, key_coords, door_coords, box_coords)


def gridworld_heuristic(state: np.ndarray) -> int:
    """Admissible, consistent Manhattan distance from agent to nearest goal cell."""
    arr = np.asarray(state, dtype=np.uint8)
    if bool(np.any((arr[AGENT] & arr[GOAL]) != 0)):
        return 0
    agent_coords = np.argwhere(arr[AGENT] > 0)
    goal_coords = np.argwhere(arr[GOAL] > 0)
    if len(agent_coords) != 1 or len(goal_coords) == 0:
        return 0
    ar, ac = int(agent_coords[0, 0]), int(agent_coords[0, 1])
    return min(abs(int(pt[0]) - ar) + abs(int(pt[1]) - ac) for pt in goal_coords)


def _is_goal_reached(state: np.ndarray) -> bool:
    return bool(np.any((state[AGENT] & state[GOAL]) != 0))


def _is_hazard_hit(state: np.ndarray) -> bool:
    return bool(np.any((state[AGENT] & state[HAZARD]) != 0))


def plan_bfs(
    initial_state: np.ndarray,
    *,
    max_steps: int = 24,
    max_expansions: int = 6000,
) -> PlanResult:
    """Exact breadth-first search over deterministic GridWorldEnv transitions."""
    started = time.perf_counter()
    start = np.asarray(initial_state, dtype=np.uint8)
    ok, errs = validate_state_invariants(start)
    if not ok:
        return PlanResult(
            planner="bfs",
            status="unsolved",
            actions=[],
            path_length=0,
            node_expansions=0,
            elapsed_ms=(time.perf_counter() - started) * 1000.0,
            predicted_goal=False,
            predicted_confidence=0.0,
            provenance=EXACT_PROVENANCE,
            source_type=EXACT_SOURCE_TYPE,
            verified=True,
            metadata={"reason": f"invalid initial state: {errs}"},
        )
    if _is_goal_reached(start):
        return PlanResult(
            planner="bfs",
            status="solved",
            actions=[],
            path_length=0,
            node_expansions=0,
            elapsed_ms=(time.perf_counter() - started) * 1000.0,
            predicted_goal=True,
            predicted_confidence=1.0,
            provenance=EXACT_PROVENANCE,
            source_type=EXACT_SOURCE_TYPE,
            verified=True,
        )
    if _is_hazard_hit(start):
        return PlanResult(
            planner="bfs",
            status="unsolved",
            actions=[],
            path_length=0,
            node_expansions=0,
            elapsed_ms=(time.perf_counter() - started) * 1000.0,
            predicted_goal=False,
            predicted_confidence=0.0,
            provenance=EXACT_PROVENANCE,
            source_type=EXACT_SOURCE_TYPE,
            verified=True,
            metadata={"reason": "initial state starts on hazard"},
        )

    queue: deque[tuple[np.ndarray, list[int]]] = deque([(start, [])])
    visited = {compact_state_key(start)}
    expansions = 0

    while queue and expansions < max_expansions:
        cur, path = queue.popleft()
        if _is_goal_reached(cur):
            return PlanResult(
                planner="bfs",
                status="solved",
                actions=path,
                path_length=len(path),
                node_expansions=expansions,
                elapsed_ms=(time.perf_counter() - started) * 1000.0,
                predicted_goal=True,
                predicted_confidence=1.0,
                provenance=EXACT_PROVENANCE,
                source_type=EXACT_SOURCE_TYPE,
                verified=True,
            )
        if len(path) >= max_steps:
            continue
        expansions += 1
        for action in MOVE_ACTIONS:
            nxt, _, done, info = step_state(cur, action)
            if done and info["event"] != "goal":
                continue
            key = compact_state_key(nxt)
            if key not in visited:
                visited.add(key)
                queue.append((nxt, [*path, action]))

    return PlanResult(
        planner="bfs",
        status="unsolved",
        actions=[],
        path_length=0,
        node_expansions=expansions,
        elapsed_ms=(time.perf_counter() - started) * 1000.0,
        predicted_goal=False,
        predicted_confidence=0.0,
        provenance=EXACT_PROVENANCE,
        source_type=EXACT_SOURCE_TYPE,
        verified=True,
        metadata={"reason": "search exhausted max_steps or max_expansions"},
    )


def plan_astar(
    initial_state: np.ndarray,
    *,
    max_steps: int = 24,
    max_expansions: int = 6000,
) -> PlanResult:
    """Optimal A* search over deterministic GridWorldEnv using Manhattan goal heuristic."""
    started = time.perf_counter()
    start = np.asarray(initial_state, dtype=np.uint8)
    ok, errs = validate_state_invariants(start)
    if not ok:
        return PlanResult(
            planner="astar",
            status="unsolved",
            actions=[],
            path_length=0,
            node_expansions=0,
            elapsed_ms=(time.perf_counter() - started) * 1000.0,
            predicted_goal=False,
            predicted_confidence=0.0,
            provenance=EXACT_PROVENANCE,
            source_type=EXACT_SOURCE_TYPE,
            verified=True,
            metadata={"reason": f"invalid initial state: {errs}"},
        )
    if _is_goal_reached(start):
        return PlanResult(
            planner="astar",
            status="solved",
            actions=[],
            path_length=0,
            node_expansions=0,
            elapsed_ms=(time.perf_counter() - started) * 1000.0,
            predicted_goal=True,
            predicted_confidence=1.0,
            provenance=EXACT_PROVENANCE,
            source_type=EXACT_SOURCE_TYPE,
            verified=True,
        )
    if _is_hazard_hit(start):
        return PlanResult(
            planner="astar",
            status="unsolved",
            actions=[],
            path_length=0,
            node_expansions=0,
            elapsed_ms=(time.perf_counter() - started) * 1000.0,
            predicted_goal=False,
            predicted_confidence=0.0,
            provenance=EXACT_PROVENANCE,
            source_type=EXACT_SOURCE_TYPE,
            verified=True,
            metadata={"reason": "initial state starts on hazard"},
        )

    start_key = compact_state_key(start)
    best_g: dict[tuple[Any, ...], int] = {start_key: 0}
    counter = 0
    h0 = gridworld_heuristic(start)
    heap: list[tuple[int, int, int, tuple[Any, ...], np.ndarray, list[int]]] = [
        (h0, h0, counter, start_key, start, [])
    ]
    expansions = 0

    while heap and expansions < max_expansions:
        _, _, _, cur_key, cur, path = heapq.heappop(heap)
        g = len(path)
        if g > best_g.get(cur_key, g + 1):
            continue
        if _is_goal_reached(cur):
            return PlanResult(
                planner="astar",
                status="solved",
                actions=path,
                path_length=g,
                node_expansions=expansions,
                elapsed_ms=(time.perf_counter() - started) * 1000.0,
                predicted_goal=True,
                predicted_confidence=1.0,
                provenance=EXACT_PROVENANCE,
                source_type=EXACT_SOURCE_TYPE,
                verified=True,
            )
        if g >= max_steps:
            continue
        expansions += 1
        next_g = g + 1
        for action in MOVE_ACTIONS:
            nxt, _, done, info = step_state(cur, action)
            if done and info["event"] != "goal":
                continue
            nxt_key = compact_state_key(nxt)
            if next_g < best_g.get(nxt_key, max_steps + 1):
                best_g[nxt_key] = next_g
                h = gridworld_heuristic(nxt)
                if next_g + h <= max_steps:
                    counter += 1
                    heapq.heappush(
                        heap,
                        (next_g + h, h, counter, nxt_key, nxt, [*path, action]),
                    )

    return PlanResult(
        planner="astar",
        status="unsolved",
        actions=[],
        path_length=0,
        node_expansions=expansions,
        elapsed_ms=(time.perf_counter() - started) * 1000.0,
        predicted_goal=False,
        predicted_confidence=0.0,
        provenance=EXACT_PROVENANCE,
        source_type=EXACT_SOURCE_TYPE,
        verified=True,
        metadata={"reason": "search exhausted max_steps or max_expansions"},
    )


def plan_random_walk(
    initial_state: np.ndarray,
    *,
    max_steps: int = 24,
    seed: int = 1337,
) -> PlanResult:
    """Empirical non-search baseline choosing seeded random movement actions."""
    started = time.perf_counter()
    cur = np.asarray(initial_state, dtype=np.uint8).copy()
    ok, errs = validate_state_invariants(cur)
    if not ok:
        return PlanResult(
            planner="random-walk",
            status="unsolved",
            actions=[],
            path_length=0,
            node_expansions=0,
            elapsed_ms=(time.perf_counter() - started) * 1000.0,
            predicted_goal=False,
            predicted_confidence=0.0,
            provenance=EXACT_PROVENANCE,
            source_type=EXACT_SOURCE_TYPE,
            verified=True,
            metadata={"reason": f"invalid initial state: {errs}"},
        )
    if _is_goal_reached(cur):
        return PlanResult(
            planner="random-walk",
            status="solved",
            actions=[],
            path_length=0,
            node_expansions=0,
            elapsed_ms=(time.perf_counter() - started) * 1000.0,
            predicted_goal=True,
            predicted_confidence=1.0,
            provenance=EXACT_PROVENANCE,
            source_type=EXACT_SOURCE_TYPE,
            verified=True,
        )

    rng = random.Random(int(seed))
    actions: list[int] = []
    solved = False
    for _ in range(max_steps):
        act = rng.choice(MOVE_ACTIONS)
        actions.append(act)
        cur, _, done, info = step_state(cur, act)
        if done:
            solved = info["event"] == "goal"
            break

    return PlanResult(
        planner="random-walk",
        status="solved" if solved else "unsolved",
        actions=actions,
        path_length=len(actions),
        node_expansions=len(actions),
        elapsed_ms=(time.perf_counter() - started) * 1000.0,
        predicted_goal=solved,
        predicted_confidence=1.0 if solved else 0.0,
        provenance=EXACT_PROVENANCE,
        source_type=EXACT_SOURCE_TYPE,
        verified=True,
        metadata={"seed": int(seed)},
    )


def execute_plan_in_env(
    initial_state: np.ndarray,
    actions: Sequence[int | str],
    *,
    max_steps: int | None = None,
) -> dict[str, Any]:
    """Execute an action sequence in exact GridWorldEnv to audit ground-truth outcome."""
    env = GridWorldEnv()
    start = env.reset(initial_state)

    if _is_goal_reached(start):
        return {
            "goal_reached": True,
            "hazard_hit": False,
            "steps_executed": 0,
            "total_reward": 0.0,
            "illegal_actions": 0,
            "events": ["already_at_goal"],
            "final_state": start,
            "provenance": EXACT_PROVENANCE,
            "source_type": EXACT_SOURCE_TYPE,
            "verified": True,
        }
    if _is_hazard_hit(start):
        return {
            "goal_reached": False,
            "hazard_hit": True,
            "steps_executed": 0,
            "total_reward": 0.0,
            "illegal_actions": 0,
            "events": ["started_on_hazard"],
            "final_state": start,
            "provenance": EXACT_PROVENANCE,
            "source_type": EXACT_SOURCE_TYPE,
            "verified": True,
        }

    limit = len(actions) if max_steps is None else min(len(actions), int(max_steps))
    total_reward = 0.0
    illegal_actions = 0
    events: list[str] = []
    goal_reached = False
    hazard_hit = False
    steps_executed = 0

    for idx in range(limit):
        try:
            act_id = resolve_action(actions[idx])
        except WorldDataError:
            illegal_actions += 1
            events.append("invalid_action")
            continue
        _, reward, done, info = env.step(act_id)
        steps_executed += 1
        total_reward += float(reward)
        event = str(info["event"])
        events.append(event)
        if event in {"wall_bump", "door_blocked", "box_blocked"}:
            illegal_actions += 1
        if done:
            goal_reached = event == "goal"
            hazard_hit = event == "hazard"
            break

    return {
        "goal_reached": bool(goal_reached),
        "hazard_hit": bool(hazard_hit),
        "steps_executed": int(steps_executed),
        "total_reward": float(total_reward),
        "illegal_actions": int(illegal_actions),
        "events": events,
        "final_state": env.state,
        "provenance": EXACT_PROVENANCE,
        "source_type": EXACT_SOURCE_TYPE,
        "verified": True,
    }
