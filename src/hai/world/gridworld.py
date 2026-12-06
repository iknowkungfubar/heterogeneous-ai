from __future__ import annotations

import hashlib
import json
import random
from collections import Counter, deque
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from hai.data.pipeline import sha256_file

PLANES: tuple[str, ...] = (
    "wall",
    "agent",
    "key",
    "locked_door",
    "box",
    "hazard",
    "goal",
    "has_key",
)
PLANE_INDEX: dict[str, int] = {name: idx for idx, name in enumerate(PLANES)}

ACTIONS: tuple[str, ...] = ("stay", "up", "down", "left", "right")
ACTION_INDEX: dict[str, int] = {name: idx for idx, name in enumerate(ACTIONS)}
ACTION_DELTAS: tuple[tuple[int, int], ...] = (
    (0, 0),
    (-1, 0),
    (1, 0),
    (0, -1),
    (0, 1),
)

WALL = 0
AGENT = 1
KEY = 2
LOCKED_DOOR = 3
BOX = 4
HAZARD = 5
GOAL = 6
HAS_KEY = 7


class WorldDataError(ValueError):
    """Raised when GridWorld config, state, or dataset governance checks fail."""


def resolve_action(action: int | str) -> int:
    """Convert an integer or string action into a validated action ID in [0, 4]."""
    if isinstance(action, str):
        key = action.strip().lower()
        if key not in ACTION_INDEX:
            raise WorldDataError(f"unknown GridWorld action: {action!r}")
        return ACTION_INDEX[key]
    if isinstance(action, (bool, np.bool_)):
        raise WorldDataError(f"action cannot be bool: {action!r}")
    idx = int(action)
    if not 0 <= idx < len(ACTIONS):
        raise WorldDataError(f"action out of range [0, {len(ACTIONS) - 1}]: {idx}")
    return idx


def layout_hash(state: np.ndarray) -> str:
    """Compute canonical SHA-256 hex digest of a discrete GridWorld state tensor."""
    arr = np.asarray(state, dtype=np.uint8)
    return hashlib.sha256(arr.tobytes()).hexdigest()


def is_terminal_state(state: np.ndarray) -> bool:
    """Return True when the agent stands on a hazard or goal cell."""
    arr = np.asarray(state, dtype=np.uint8)
    return bool(np.any((arr[AGENT] & arr[HAZARD]) != 0) or np.any((arr[AGENT] & arr[GOAL]) != 0))


def validate_state_invariants(state: np.ndarray) -> tuple[bool, list[str]]:
    """Verify structural and physical invariants of an (8, G, G) binary GridWorld state."""
    errors: list[str] = []
    arr = np.asarray(state)
    if arr.ndim != 3 or arr.shape[0] != len(PLANES) or arr.shape[1] != arr.shape[2]:
        return False, [f"expected shape ({len(PLANES)}, G, G), got {tuple(arr.shape)}"]
    if arr.shape[1] < 4:
        errors.append(f"grid size must be >= 4, got {arr.shape[1]}")

    unique_vals = set(np.unique(arr).tolist())
    if not unique_vals.issubset({0, 1}):
        errors.append(f"state must be binary {{0, 1}}, found {sorted(unique_vals)}")

    u8 = (arr > 0).astype(np.uint8)
    agent_count = int(u8[AGENT].sum())
    if agent_count != 1:
        errors.append(f"expected exactly 1 agent cell, found {agent_count}")

    wall_overlap = u8[WALL] & (
        u8[AGENT] | u8[KEY] | u8[LOCKED_DOOR] | u8[BOX] | u8[HAZARD] | u8[GOAL]
    )
    if int(wall_overlap.sum()) != 0:
        errors.append("wall overlaps non-wall entity")

    if int((u8[AGENT] & (u8[LOCKED_DOOR] | u8[BOX])).sum()) != 0:
        errors.append("agent overlaps impassable locked_door or box")

    has_key_sum = int(u8[HAS_KEY].sum())
    if has_key_sum not in (0, int(u8.shape[1] * u8.shape[2])):
        errors.append("has_key plane must be spatially uniform (all 0 or all 1)")

    return not errors, errors


def step_state(
    state: np.ndarray, action: int | str
) -> tuple[np.ndarray, float, bool, dict[str, Any]]:
    """Pure deterministic GridWorld transition function."""
    act = resolve_action(action)
    arr = np.asarray(state, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[0] != len(PLANES) or arr.shape[1] != arr.shape[2]:
        raise WorldDataError(f"invalid state shape: {tuple(arr.shape)}")
    grid_size = arr.shape[1]

    if is_terminal_state(arr):
        return arr.copy(), 0.0, True, {"event": "terminal_absorbed"}

    nxt = arr.copy()
    if act == 0:
        return nxt, -0.01, False, {"event": "stay"}

    agent_coords = np.argwhere(arr[AGENT] > 0)
    if len(agent_coords) != 1:
        raise WorldDataError(f"state must contain exactly 1 agent, found {len(agent_coords)}")
    ar, ac = int(agent_coords[0, 0]), int(agent_coords[0, 1])
    dr, dc = ACTION_DELTAS[act]
    nr, nc = ar + dr, ac + dc

    if not (0 <= nr < grid_size and 0 <= nc < grid_size) or arr[WALL, nr, nc] != 0:
        return nxt, -0.01, False, {"event": "wall_bump"}

    if arr[LOCKED_DOOR, nr, nc] != 0:
        has_key = bool(arr[HAS_KEY, 0, 0] != 0)
        if not has_key:
            return nxt, -0.01, False, {"event": "door_blocked"}
        nxt[LOCKED_DOOR, nr, nc] = 0
        nxt[AGENT, ar, ac] = 0
        nxt[AGENT, nr, nc] = 1
        return nxt, -0.01, False, {"event": "door_unlock"}

    if arr[BOX, nr, nc] != 0:
        br, bc = nr + dr, nc + dc
        if not (0 <= br < grid_size and 0 <= bc < grid_size):
            return nxt, -0.01, False, {"event": "box_blocked"}
        occupied = (
            arr[WALL, br, bc] != 0
            or arr[LOCKED_DOOR, br, bc] != 0
            or arr[BOX, br, bc] != 0
            or arr[HAZARD, br, bc] != 0
            or arr[KEY, br, bc] != 0
            or arr[GOAL, br, bc] != 0
        )
        if occupied:
            return nxt, -0.01, False, {"event": "box_blocked"}
        nxt[BOX, nr, nc] = 0
        nxt[BOX, br, bc] = 1
        nxt[AGENT, ar, ac] = 0
        nxt[AGENT, nr, nc] = 1
        return nxt, -0.01, False, {"event": "box_push"}

    nxt[AGENT, ar, ac] = 0
    nxt[AGENT, nr, nc] = 1
    reward = -0.01
    done = False
    event = "move"

    if arr[KEY, nr, nc] != 0:
        nxt[KEY, nr, nc] = 0
        nxt[HAS_KEY, :, :] = 1
        reward += 0.20
        event = "key_pickup"

    if arr[HAZARD, nr, nc] != 0:
        reward = -1.0
        done = True
        event = "hazard"
    elif arr[GOAL, nr, nc] != 0:
        reward = 1.0
        done = True
        event = "goal"

    return nxt, float(reward), done, {"event": event}


class GridWorldEnv:
    """Deterministic 8-plane GridWorld simulator for P26/P27."""

    def __init__(self, grid_size: int = 8) -> None:
        if grid_size < 4:
            raise WorldDataError("grid_size must be >= 4")
        self.grid_size = int(grid_size)
        self._state: np.ndarray | None = None
        self.done: bool = False

    @property
    def state(self) -> np.ndarray:
        if self._state is None:
            raise WorldDataError("GridWorldEnv.reset() must be called before reading state")
        return self._state.copy()

    def reset(self, state: np.ndarray | None = None, *, seed: int | None = None) -> np.ndarray:
        if state is not None:
            arr = np.asarray(state, dtype=np.uint8).copy()
            ok, errors = validate_state_invariants(arr)
            if not ok:
                raise WorldDataError(f"invalid initial GridWorld state: {errors}")
            self.grid_size = int(arr.shape[1])
            self._state = arr
        else:
            rng = random.Random(0 if seed is None else int(seed))
            self._state = sample_solvable_layout(rng, grid_size=self.grid_size)
        self.done = is_terminal_state(self._state)
        return self._state.copy()

    def step(self, action: int | str) -> tuple[np.ndarray, float, bool, dict[str, Any]]:
        if self._state is None:
            raise WorldDataError("GridWorldEnv.reset() must be called before step()")
        nxt, reward, done, info = step_state(self._state, action)
        self._state = nxt
        self.done = done
        return nxt.copy(), reward, done, info


def _compact_bfs_key(state: np.ndarray) -> tuple[Any, ...]:
    agent_xy = tuple(int(v) for v in np.argwhere(state[AGENT] > 0)[0])
    has_key = int(state[HAS_KEY, 0, 0] != 0)
    key_coords = tuple(tuple(int(v) for v in pt) for pt in np.argwhere(state[KEY] > 0))
    door_coords = tuple(tuple(int(v) for v in pt) for pt in np.argwhere(state[LOCKED_DOOR] > 0))
    box_coords = tuple(tuple(int(v) for v in pt) for pt in np.argwhere(state[BOX] > 0))
    return (agent_xy, has_key, key_coords, door_coords, box_coords)


def solve_bfs(initial_state: np.ndarray, *, max_expansions: int = 6000) -> list[int] | None:
    """Return shortest exact action sequence reaching goal without hitting hazard, or None."""
    start = np.asarray(initial_state, dtype=np.uint8)
    ok, _ = validate_state_invariants(start)
    if not ok:
        return None
    if bool(np.any((start[AGENT] & start[GOAL]) != 0)):
        return []
    if bool(np.any((start[AGENT] & start[HAZARD]) != 0)):
        return None

    start_key = _compact_bfs_key(start)
    queue: deque[tuple[np.ndarray, list[int]]] = deque([(start, [])])
    visited = {start_key}
    expansions = 0

    while queue and expansions < max_expansions:
        cur, path = queue.popleft()
        expansions += 1
        for action in (1, 2, 3, 4):
            nxt, _, done, info = step_state(cur, action)
            if info["event"] == "goal":
                return [*path, action]
            if done:
                continue
            key = _compact_bfs_key(nxt)
            if key not in visited:
                visited.add(key)
                queue.append((nxt, [*path, action]))
    return None


def is_solvable_bfs(initial_state: np.ndarray, *, max_expansions: int = 6000) -> bool:
    """Return True if exact BFS finds a collision/hazard-free path to goal."""
    return solve_bfs(initial_state, max_expansions=max_expansions) is not None


def sample_solvable_layout(rng: random.Random, grid_size: int = 8) -> np.ndarray:
    """Sample a deterministic, BFS-solvable 8-plane GridWorld starting state."""
    if grid_size < 6:
        raise WorldDataError("sample_solvable_layout requires grid_size >= 6")
    interior = [(r, c) for r in range(1, grid_size - 1) for c in range(1, grid_size - 1)]

    for _ in range(500):
        state = np.zeros((len(PLANES), grid_size, grid_size), dtype=np.uint8)
        state[WALL, 0, :] = 1
        state[WALL, -1, :] = 1
        state[WALL, :, 0] = 1
        state[WALL, :, -1] = 1

        num_walls = rng.randint(4, 7)
        num_hazards = rng.randint(1, 2)
        needed = num_walls + num_hazards + 5  # agent, key, door, box, goal
        chosen = rng.sample(interior, needed)
        idx = 0
        for r, c in chosen[:num_walls]:
            state[WALL, r, c] = 1
        idx += num_walls

        agent_rc = chosen[idx]
        key_rc = chosen[idx + 1]
        door_rc = chosen[idx + 2]
        box_rc = chosen[idx + 3]
        goal_rc = chosen[idx + 4]
        hazard_rcs = chosen[idx + 5 :]

        state[AGENT, agent_rc[0], agent_rc[1]] = 1
        state[KEY, key_rc[0], key_rc[1]] = 1
        state[LOCKED_DOOR, door_rc[0], door_rc[1]] = 1
        state[BOX, box_rc[0], box_rc[1]] = 1
        state[GOAL, goal_rc[0], goal_rc[1]] = 1
        for hr, hc in hazard_rcs:
            state[HAZARD, hr, hc] = 1

        ok, _ = validate_state_invariants(state)
        if ok and is_solvable_bfs(state):
            return state
    raise WorldDataError("failed to sample a BFS-solvable layout within 500 attempts")


def _greedy_direction_towards(
    src: tuple[int, int], dst: tuple[int, int], rng: random.Random
) -> int:
    dr = dst[0] - src[0]
    dc = dst[1] - src[1]
    candidates: list[int] = []
    if dr < 0:
        candidates.append(1)
    elif dr > 0:
        candidates.append(2)
    if dc < 0:
        candidates.append(3)
    elif dc > 0:
        candidates.append(4)
    if not candidates:
        return rng.randint(0, 4)
    return rng.choice(candidates)


def _nearest_target(state: np.ndarray, plane: int) -> tuple[int, int] | None:
    coords = np.argwhere(state[plane] > 0)
    if len(coords) == 0:
        return None
    ar, ac = (int(v) for v in np.argwhere(state[AGENT] > 0)[0])
    best = min(
        ((int(pt[0]), int(pt[1])) for pt in coords),
        key=lambda pt: abs(pt[0] - ar) + abs(pt[1] - ac),
    )
    return best


def _safe_exploratory_action(
    state: np.ndarray, rng: random.Random, *, allow_hazard: bool = False
) -> int:
    candidates = [0, 1, 2, 3, 4]
    rng.shuffle(candidates)
    if allow_hazard:
        return candidates[0]
    safe = []
    for act in candidates:
        _, _, done, _ = step_state(state, act)
        if not done:
            safe.append(act)
    return safe[0] if safe else candidates[0]


def record_trajectories_for_layout(
    initial_state: np.ndarray,
    rng: random.Random,
    *,
    num_trajectories: int = 6,
    rollout_steps: int = 14,
) -> tuple[dict[str, np.ndarray], Counter[str]]:
    """Record diverse multi-step trajectories covering key/door/box/wall/hazard/goal physics."""
    grid_size = int(initial_state.shape[1])
    states = np.zeros(
        (num_trajectories, rollout_steps + 1, len(PLANES), grid_size, grid_size),
        dtype=np.uint8,
    )
    actions = np.zeros((num_trajectories, rollout_steps), dtype=np.uint8)
    rewards = np.zeros((num_trajectories, rollout_steps), dtype=np.float32)
    dones = np.zeros((num_trajectories, rollout_steps), dtype=np.uint8)
    events: Counter[str] = Counter()

    bfs_path = solve_bfs(initial_state) or []

    for traj_idx in range(num_trajectories):
        cur = initial_state.copy()
        states[traj_idx, 0] = cur
        mode = traj_idx % 6

        for step_idx in range(rollout_steps):
            if is_terminal_state(cur):
                act = rng.randint(0, 4)
            elif mode == 0:
                if step_idx < len(bfs_path) and rng.random() > 0.15:
                    act = bfs_path[step_idx]
                else:
                    act = _safe_exploratory_action(cur, rng, allow_hazard=step_idx >= 8)
            elif mode == 1:
                ar, ac = (int(v) for v in np.argwhere(cur[AGENT] > 0)[0])
                box_pt = _nearest_target(cur, BOX)
                if box_pt is not None and rng.random() < 0.75:
                    act = _greedy_direction_towards((ar, ac), box_pt, rng)
                else:
                    act = _safe_exploratory_action(cur, rng, allow_hazard=step_idx >= 9)
            elif mode == 2:
                ar, ac = (int(v) for v in np.argwhere(cur[AGENT] > 0)[0])
                door_pt = _nearest_target(cur, LOCKED_DOOR)
                key_pt = _nearest_target(cur, KEY)
                if step_idx < 4 and door_pt is not None:
                    act = _greedy_direction_towards((ar, ac), door_pt, rng)
                elif key_pt is not None and rng.random() < 0.8:
                    act = _greedy_direction_towards((ar, ac), key_pt, rng)
                elif door_pt is not None and rng.random() < 0.8:
                    act = _greedy_direction_towards((ar, ac), door_pt, rng)
                else:
                    act = _safe_exploratory_action(cur, rng, allow_hazard=step_idx >= 9)
            elif mode == 3:
                ar, ac = (int(v) for v in np.argwhere(cur[AGENT] > 0)[0])
                haz_pt = _nearest_target(cur, HAZARD)
                if step_idx >= 6 and haz_pt is not None and rng.random() < 0.8:
                    act = _greedy_direction_towards((ar, ac), haz_pt, rng)
                else:
                    act = _safe_exploratory_action(cur, rng, allow_hazard=False)
            else:
                act = _safe_exploratory_action(cur, rng, allow_hazard=step_idx >= 10)

            nxt, reward, done, info = step_state(cur, act)
            states[traj_idx, step_idx + 1] = nxt
            actions[traj_idx, step_idx] = act
            rewards[traj_idx, step_idx] = reward
            dones[traj_idx, step_idx] = int(done)
            events[str(info["event"])] += 1
            cur = nxt

    return {
        "states": states,
        "actions": actions,
        "rewards": rewards,
        "dones": dones,
    }, events


def load_world_config(config_path: Path) -> dict[str, Any]:
    """Load and validate a P26 world-model YAML configuration."""
    if not config_path.is_file():
        raise WorldDataError(f"world config not found: {config_path}")
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise WorldDataError(f"world config must be a YAML mapping: {config_path}")
    if config.get("environment") != "gridworld":
        raise WorldDataError("world config environment must be 'gridworld'")
    if config.get("initialization") != "random":
        raise WorldDataError("primary track world model initialization must be 'random'")
    return config


def _validate_relative_filename(name: str) -> None:
    if not name or "/" in name or "\\" in name or ".." in name or "\x00" in name:
        raise WorldDataError(f"unsafe split filename in manifest: {name!r}")


def _resolve_repo_path(root: Path, rel_path: str | Path) -> Path:
    candidate = Path(rel_path)
    if candidate.is_absolute():
        raise WorldDataError(f"world dataset paths must be repository-relative: {rel_path}")
    resolved_root = root.resolve()
    resolved = (resolved_root / candidate).resolve()
    if resolved != resolved_root and resolved_root not in resolved.parents:
        raise WorldDataError(f"path escapes repository root: {rel_path}")
    return resolved


def generate_gridworld_dataset(
    config_path: Path, root: Path, *, overwrite: bool = False
) -> dict[str, Any]:
    """Generate layout-disjoint, BFS-solvable gridworld-v1 splits with SHA-256 manifest."""
    config = load_world_config(config_path)
    grid_size = int(config.get("grid_size", 8))
    train_n = int(config.get("train_layouts", 512))
    val_n = int(config.get("validation_layouts", 128))
    test_n = int(config.get("test_layouts", 128))
    if val_n < 2:
        raise WorldDataError("validation_layouts must be >= 2 for disjoint cal/eval splits")
    val_cal_n = val_n // 2
    val_eval_n = val_n - val_cal_n
    traj_per_layout = int(config.get("trajectories_per_layout", 6))
    rollout_steps = int(config.get("rollout_steps", 14))
    seed = int(config.get("seed", 1337))

    data_dir = _resolve_repo_path(root, config.get("data_dir", "data/world/gridworld-v1"))
    manifest_path = data_dir / "manifest.json"
    if manifest_path.is_file() and not overwrite:
        return verify_gridworld_dataset(config_path, root)

    data_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    seen_hashes: set[str] = set()
    split_specs = (
        ("train", train_n),
        ("validation_cal", val_cal_n),
        ("validation_eval", val_eval_n),
        ("test", test_n),
    )

    manifest_splits: dict[str, dict[str, Any]] = {}
    all_events: Counter[str] = Counter()

    for split_name, count in split_specs:
        split_states: list[np.ndarray] = []
        split_actions: list[np.ndarray] = []
        split_rewards: list[np.ndarray] = []
        split_dones: list[np.ndarray] = []
        split_hashes: list[str] = []

        layouts_added = 0
        while layouts_added < count:
            layout = sample_solvable_layout(rng, grid_size=grid_size)
            lhash = layout_hash(layout)
            if lhash in seen_hashes:
                continue
            seen_hashes.add(lhash)
            trajs, events = record_trajectories_for_layout(
                layout,
                rng,
                num_trajectories=traj_per_layout,
                rollout_steps=rollout_steps,
            )
            all_events.update(events)
            split_states.append(trajs["states"])
            split_actions.append(trajs["actions"])
            split_rewards.append(trajs["rewards"])
            split_dones.append(trajs["dones"])
            split_hashes.extend([lhash] * traj_per_layout)
            layouts_added += 1

        states_arr = np.concatenate(split_states, axis=0)
        actions_arr = np.concatenate(split_actions, axis=0)
        rewards_arr = np.concatenate(split_rewards, axis=0)
        dones_arr = np.concatenate(split_dones, axis=0)
        hashes_arr = np.asarray(split_hashes, dtype="<U64")

        filename = f"{split_name}.npz"
        split_path = data_dir / filename
        np.savez_compressed(
            split_path,
            states=states_arr,
            actions=actions_arr,
            rewards=rewards_arr,
            dones=dones_arr,
            layout_hashes=hashes_arr,
        )
        manifest_splits[split_name] = {
            "file": filename,
            "sha256": sha256_file(split_path),
            "layouts": count,
            "trajectories": int(states_arr.shape[0]),
            "transitions": int(actions_arr.shape[0] * actions_arr.shape[1]),
        }

    manifest = {
        "schema_version": 1,
        "dataset_id": "gridworld-v1",
        "environment": "gridworld",
        "grid_size": grid_size,
        "num_planes": len(PLANES),
        "planes": list(PLANES),
        "num_actions": len(ACTIONS),
        "actions": list(ACTIONS),
        "rollout_steps": rollout_steps,
        "trajectories_per_layout": traj_per_layout,
        "seed": seed,
        "external_download": False,
        "source_overlap_with_train": False,
        "physics_events": dict(sorted(all_events.items())),
        "splits": manifest_splits,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    verified = verify_gridworld_dataset(config_path, root)
    return {
        **verified,
        "generated": True,
        "physics_events": manifest["physics_events"],
    }


def load_gridworld_split(data_dir: Path, split: str) -> dict[str, Any]:
    """Load and checksum-verify a governed gridworld-v1 split using allow_pickle=False."""
    manifest_path = data_dir / "manifest.json"
    if not manifest_path.is_file():
        raise WorldDataError(f"gridworld manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    splits = manifest.get("splits", {})
    if split not in splits:
        raise WorldDataError(f"unknown gridworld split {split!r}; expected {sorted(splits)}")
    entry = splits[split]
    filename = str(entry["file"])
    _validate_relative_filename(filename)
    split_path = data_dir / filename
    if not split_path.is_file():
        raise WorldDataError(f"gridworld split file missing: {split_path}")
    actual_sha = sha256_file(split_path)
    expected_sha = str(entry["sha256"]).lower()
    if actual_sha != expected_sha:
        raise WorldDataError(
            f"gridworld split {split} SHA-256 mismatch: expected {expected_sha}, got {actual_sha}"
        )
    with np.load(split_path, allow_pickle=False) as data:
        return {
            "states": np.asarray(data["states"], dtype=np.uint8),
            "actions": np.asarray(data["actions"], dtype=np.uint8),
            "rewards": np.asarray(data["rewards"], dtype=np.float32),
            "dones": np.asarray(data["dones"], dtype=np.uint8),
            "layout_hashes": [str(h) for h in data["layout_hashes"].tolist()],
            "manifest": manifest,
            "manifest_sha256": sha256_file(manifest_path),
            "split_sha256": actual_sha,
        }


def verify_gridworld_dataset(config_path: Path, root: Path) -> dict[str, Any]:
    """Verify gridworld-v1 manifest, split SHA-256 checksums, and layout disjointness."""
    config = load_world_config(config_path)
    data_dir = _resolve_repo_path(root, config.get("data_dir", "data/world/gridworld-v1"))
    manifest_path = data_dir / "manifest.json"
    if not manifest_path.is_file():
        raise WorldDataError(f"gridworld manifest missing: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("source_overlap_with_train") is not False:
        raise WorldDataError("gridworld manifest must declare source_overlap_with_train: false")

    expected_splits = ("train", "validation_cal", "validation_eval", "test")
    hashes_by_split: dict[str, set[str]] = {}
    summary_splits: dict[str, Any] = {}

    for split_name in expected_splits:
        loaded = load_gridworld_split(data_dir, split_name)
        layout_set = set(loaded["layout_hashes"])
        hashes_by_split[split_name] = layout_set
        summary_splits[split_name] = {
            "layouts": len(layout_set),
            "trajectories": int(loaded["states"].shape[0]),
            "transitions": int(loaded["actions"].shape[0] * loaded["actions"].shape[1]),
            "sha256": loaded["split_sha256"],
        }

    train_hashes = hashes_by_split["train"]
    val_hashes = hashes_by_split["validation_cal"] | hashes_by_split["validation_eval"]
    test_hashes = hashes_by_split["test"]

    if not hashes_by_split["validation_cal"].isdisjoint(hashes_by_split["validation_eval"]):
        raise WorldDataError("validation_cal and validation_eval layouts overlap")
    if not train_hashes.isdisjoint(val_hashes):
        raise WorldDataError("train and validation layouts overlap")
    if not (train_hashes | val_hashes).isdisjoint(test_hashes):
        raise WorldDataError("test layouts overlap with train or validation")

    return {
        "ok": True,
        "dataset_id": manifest.get("dataset_id", "gridworld-v1"),
        "data_dir": str(data_dir),
        "manifest_sha256": sha256_file(manifest_path),
        "external_download": False,
        "source_overlap_with_train": False,
        "splits": summary_splits,
    }
