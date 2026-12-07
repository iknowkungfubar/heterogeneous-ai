from __future__ import annotations

import random
import time
from pathlib import Path
from typing import Any

import numpy as np

from hai.evaluation.multimodal_benchmark import read_multimodal_split
from hai.evaluation.multimodal_system import _resolve_calibrated_confidence
from hai.experts.protocol import ExpertAdapter
from hai.reinforcement.baselines import (
    build_orchestration_cache,
    load_benchmark_and_calibrators,
    load_orchestration_cache,
    train_xgboost_router,
)
from hai.reinforcement.env import (
    ACTION_ABSTAIN,
    ACTION_STOP_AND_ANSWER,
    EXPERT_ORDER,
    FEATURE_DIM,
    NUM_ACTIONS,
    OBS_DIM,
    OrchestrationEnv,
    ReinforcementError,
    compute_episode_reward,
    load_rl_config,
)
from hai.reinforcement.policy import (
    NumpyActorCriticPolicy,
    build_torch_actor_critic,
    save_rl_policy_artifacts,
)
from hai.verification.layer import verify_inference_result


def build_synthetic_train_perturbations(
    train_cache_rows: list[dict[str, Any]],
    *,
    fraction: float = 0.05,
    seed: int = 1337,
) -> list[dict[str, Any]]:
    """Build deterministic TRAIN-only OOD/fault/low-confidence perturbations."""
    if not train_cache_rows or fraction <= 0.0:
        return []
    rng = random.Random(int(seed))
    count = max(6, int(round(len(train_cache_rows) * float(fraction))))
    synth: list[dict[str, Any]] = []
    for idx in range(count):
        kind = idx % 3
        if kind == 0:
            # Malformed/OOD shielded probe
            synth.append(
                {
                    "id": f"synth-train:shielded:{idx:04d}",
                    "task_family": "synthetic_corrupt",
                    "answer": None,
                    "corrupt": True,
                    "relevant_experts": [],
                    "z_clipped": [0.0] * FEATURE_DIM,
                    "ood_score": 40.0,
                    "is_shielded": True,
                    "expert_outcomes": {
                        eid: {
                            "status": "not_applicable",
                            "model_version": "synth-1.0",
                            "answer": None,
                            "raw_confidence": None,
                            "calibrated_confidence": 0.0,
                            "verify_status": "not_applicable",
                            "verify_strength": "none",
                            "active_parameters": 0,
                            "latency_ms": 0.0,
                            "is_correct": False,
                        }
                        for eid in EXPERT_ORDER
                    },
                }
            )
        elif kind == 1:
            # Unshielded anomalous vector (5..11 stds) with adapter faults
            z_anom = [
                rng.choice([-1.0, 1.0]) * rng.uniform(5.0, 11.0)
                if feat_i in {16, 17, 18, 19, 21}
                else 0.0
                for feat_i in range(FEATURE_DIM)
            ]
            synth.append(
                {
                    "id": f"synth-train:error:{idx:04d}",
                    "task_family": "synthetic_corrupt",
                    "answer": None,
                    "corrupt": True,
                    "relevant_experts": [],
                    "z_clipped": z_anom,
                    "ood_score": float(max(abs(v) for v in z_anom)),
                    "is_shielded": False,
                    "expert_outcomes": {
                        eid: {
                            "status": "error",
                            "model_version": "synth-1.0",
                            "answer": None,
                            "raw_confidence": None,
                            "calibrated_confidence": 0.0,
                            "verify_status": "not_applicable",
                            "verify_strength": "none",
                            "active_parameters": 0,
                            "latency_ms": 0.0,
                            "is_correct": False,
                        }
                        for eid in EXPERT_ORDER
                    },
                }
            )
        else:
            # Distinct noisy ambiguous episode (teaches calibrated abstention)
            z_noisy = [rng.uniform(-4.0, 4.0) for _ in range(FEATURE_DIM)]
            low_outcomes: dict[str, dict[str, Any]] = {}
            for eid in EXPERT_ORDER:
                low_conf = round(rng.uniform(0.05, 0.25), 4)
                low_outcomes[eid] = {
                    "status": "ok",
                    "model_version": "synth-1.0",
                    "answer": "__synthetic_uncertain_wrong__",
                    "raw_confidence": low_conf,
                    "calibrated_confidence": low_conf,
                    "verify_status": "unverified_neural",
                    "verify_strength": "calibrated_model",
                    "active_parameters": 0,
                    "latency_ms": 0.1,
                    "is_correct": False,
                }
            synth.append(
                {
                    "id": f"synth-train:lowconf:{idx:04d}",
                    "task_family": "synthetic_uncertain",
                    "answer": "__synthetic_true_target__",
                    "corrupt": False,
                    "relevant_experts": [],
                    "z_clipped": z_noisy,
                    "ood_score": float(max(abs(v) for v in z_noisy)),
                    "is_shielded": False,
                    "expert_outcomes": low_outcomes,
                }
            )
    return synth


def _build_train_bc_pairs(
    cfg: dict[str, Any],
    train_pool: list[dict[str, Any]],
    env: OrchestrationEnv,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build TRAIN-only BC state/mask/action/return tuples from cached TRAIN rollouts."""
    gamma = float(cfg["gamma"])
    obs_list: list[np.ndarray] = []
    mask_list: list[np.ndarray] = []
    act_list: list[int] = []
    ret_list: list[float] = []

    for rec in train_pool:
        outcomes = rec["expert_outcomes"]
        is_corrupt = bool(rec.get("corrupt", False))
        obs0, mask0 = env.reset(rec, cached_outcomes=outcomes, compute_reward=True)

        if is_corrupt or env._is_shielded:
            if bool(mask0[ACTION_ABSTAIN]):
                r_ab0 = compute_episode_reward(
                    "abstain", "none", False, is_corrupt, [], env.expert_costs, cfg
                )
                obs_list.append(obs0)
                mask_list.append(mask0)
                act_list.append(ACTION_ABSTAIN)
                ret_list.append(float(r_ab0))
            if not env._is_shielded:
                valid_exp = [a for a in range(len(EXPERT_ORDER)) if bool(mask0[a])]
                if valid_exp:
                    obs1, _, done1, info1 = env.step(valid_exp[0])
                    if not done1 and bool(info1["action_mask"][ACTION_ABSTAIN]):
                        _, r_ab1, _, _ = env.step(ACTION_ABSTAIN)
                        obs_list.append(obs1)
                        mask_list.append(info1["action_mask"])
                        act_list.append(ACTION_ABSTAIN)
                        ret_list.append(float(r_ab1))
            continue

        correct_actions = [
            a
            for a in range(len(EXPERT_ORDER))
            if bool(mask0[a]) and bool(outcomes.get(EXPERT_ORDER[a], {}).get("is_correct", False))
        ]
        if correct_actions:

            def _bc_score(
                act_idx: int, cur_outcomes: dict[str, Any] = outcomes
            ) -> tuple[float, float]:
                eid = EXPERT_ORDER[act_idx]
                out = cur_outcomes[eid]
                v_status = str(out.get("verify_status", "not_applicable"))
                v_strength = str(out.get("verify_strength", "none"))
                f_status = "verified" if v_status == "verified" else "calibrated"
                r = compute_episode_reward(
                    f_status, v_strength, True, False, [eid], env.expert_costs, cfg
                )
                return (r, -float(env.expert_costs.get(eid, 0.5)))

            best_a = max(correct_actions, key=_bc_score)
            obs1, _, done1, info1 = env.step(best_a)
            if not done1 and bool(info1["action_mask"][ACTION_STOP_AND_ANSWER]):
                _, rew_term, _, _ = env.step(ACTION_STOP_AND_ANSWER)
                obs_list.append(obs0)
                mask_list.append(mask0)
                act_list.append(best_a)
                ret_list.append(float(gamma * rew_term))
                obs_list.append(obs1)
                mask_list.append(info1["action_mask"])
                act_list.append(ACTION_STOP_AND_ANSWER)
                ret_list.append(float(rew_term))
            continue

        # No expert is correct on this valid TRAIN row: avoid step-0 ABSTAIN bias;
        # step once through highest-confidence ok expert and teach post-call ABSTAIN.
        ok_actions = [
            a
            for a in range(len(EXPERT_ORDER))
            if bool(mask0[a])
            and outcomes.get(EXPERT_ORDER[a], {}).get("status") == "ok"
            and outcomes.get(EXPERT_ORDER[a], {}).get("verify_status") != "rejected"
        ]
        if ok_actions:
            a_ok = max(
                ok_actions,
                key=lambda a: (
                    float(outcomes[EXPERT_ORDER[a]].get("calibrated_confidence") or 0.0),
                    -float(env.expert_costs.get(EXPERT_ORDER[a], 0.5)),
                ),
            )
            obs1, _, done1, info1 = env.step(a_ok)
            if not done1 and bool(info1["action_mask"][ACTION_ABSTAIN]):
                _, rew_ab, _, _ = env.step(ACTION_ABSTAIN)
                obs_list.append(obs1)
                mask_list.append(info1["action_mask"])
                act_list.append(ACTION_ABSTAIN)
                ret_list.append(float(rew_ab))

    return (
        np.stack(obs_list, axis=0).astype(np.float32),
        np.stack(mask_list, axis=0).astype(bool),
        np.asarray(act_list, dtype=np.int64),
        np.asarray(ret_list, dtype=np.float32),
    )


def train_ppo_seed(
    cfg: dict[str, Any],
    train_cache_rows: list[dict[str, Any]],
    feature_mean: np.ndarray,
    feature_std: np.ndarray,
    seed: int,
    *,
    available_experts: set[str] | None = None,
    device: str = "cpu",
) -> tuple[Any, dict[str, Any]]:
    """Train one random-initialized MaskedActorCriticNet seed via clipped PPO on TRAIN only."""
    import torch
    import torch.nn as nn
    from torch.distributions import Categorical

    t0 = time.perf_counter()
    rng = random.Random(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))

    synth_rows = build_synthetic_train_perturbations(
        train_cache_rows,
        fraction=float(cfg.get("synthetic_corrupt_fraction", 0.05)),
        seed=int(seed),
    )
    train_pool = list(train_cache_rows) + synth_rows
    if not train_pool:
        raise ReinforcementError("cannot train PPO on empty TRAIN pool")

    experts_stub = (
        {eid: None for eid in available_experts} if available_experts is not None else None  # type: ignore[misc]
    )
    env = OrchestrationEnv(
        cfg,
        feature_mean,
        feature_std,
        experts=experts_stub,
    )

    net = build_torch_actor_critic(
        obs_dim=OBS_DIM,
        hidden_dims=tuple(int(v) for v in cfg["hidden_dims"]),
        num_actions=NUM_ACTIONS,
        seed=int(seed),
    ).to(device)

    bc_epochs = int(cfg.get("bc_warmup_epochs", 0))
    bc_final_loss: float | None = None
    if bc_epochs > 0:
        bc_obs_np, bc_masks_np, bc_acts_np, bc_rets_np = _build_train_bc_pairs(
            cfg, train_pool, env
        )
        bc_obs_t = torch.as_tensor(bc_obs_np, dtype=torch.float32, device=device)
        bc_masks_t = torch.as_tensor(bc_masks_np, dtype=torch.bool, device=device)
        bc_acts_t = torch.as_tensor(bc_acts_np, dtype=torch.int64, device=device)
        bc_rets_t = torch.as_tensor(bc_rets_np, dtype=torch.float32, device=device)
        bc_opt = torch.optim.Adam(net.parameters(), lr=float(cfg.get("bc_learning_rate", 0.002)))
        n_bc = int(bc_obs_t.shape[0])
        net.train()
        for _ in range(bc_epochs):
            perm = torch.randperm(n_bc, device=device)
            epoch_losses: list[float] = []
            for start in range(0, n_bc, 64):
                mb = perm[start : start + 64]
                logits, values = net(bc_obs_t[mb], bc_masks_t[mb])
                loss_bc = nn.functional.cross_entropy(
                    logits, bc_acts_t[mb]
                ) + 0.5 * nn.functional.mse_loss(values, bc_rets_t[mb])
                bc_opt.zero_grad()
                loss_bc.backward()
                nn.utils.clip_grad_norm_(net.parameters(), float(cfg["max_grad_norm"]))
                bc_opt.step()
                epoch_losses.append(float(loss_bc.item()))
            bc_final_loss = float(np.mean(epoch_losses)) if epoch_losses else 0.0

    base_lr = float(cfg["learning_rate"])
    optimizer = torch.optim.Adam(net.parameters(), lr=base_lr)

    updates = int(cfg["updates"])
    episodes_per_update = int(cfg["rollout_episodes_per_update"])
    gamma = float(cfg["gamma"])
    gae_lambda = float(cfg["gae_lambda"])
    clip_eps = float(cfg["clip_eps"])
    ent_start = float(cfg["entropy_coef"])
    ent_end = float(cfg.get("entropy_coef_end", ent_start))
    val_coef = float(cfg["value_coef"])
    max_grad_norm = float(cfg["max_grad_norm"])
    ppo_epochs = int(cfg["ppo_epochs"])
    minibatch_size = int(cfg["minibatch_size"])
    default_warmup = 0.0 if bc_epochs > 0 else 0.30
    warmup_frac = float(cfg.get("warmup_no_step0_abstain_frac", default_warmup))
    warmup_updates = int(round(updates * warmup_frac))

    pool_indices: list[int] = []

    def _next_record() -> dict[str, Any]:
        nonlocal pool_indices
        if not pool_indices:
            pool_indices = list(range(len(train_pool)))
            rng.shuffle(pool_indices)
        return train_pool[pool_indices.pop()]

    reward_history: list[float] = []

    for upd in range(updates):
        frac = float(upd) / float(max(1, updates - 1))
        ent_coef = ent_start + frac * (ent_end - ent_start)
        cur_lr = base_lr * (1.0 - 0.8 * frac)
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        ep_obs: list[np.ndarray] = []
        ep_masks: list[np.ndarray] = []
        ep_acts: list[int] = []
        ep_logps: list[float] = []
        ep_advs: list[float] = []
        ep_rets: list[float] = []
        ep_rewards: list[float] = []

        net.eval()
        for _ in range(episodes_per_update):
            rec = _next_record()
            obs, mask = env.reset(rec, cached_outcomes=rec["expert_outcomes"], compute_reward=True)

            traj_obs: list[np.ndarray] = []
            traj_masks: list[np.ndarray] = []
            traj_acts: list[int] = []
            traj_logps: list[float] = []
            traj_vals: list[float] = []
            traj_rews: list[float] = []
            traj_dones: list[float] = []

            done = False
            while not done:
                rollout_mask = mask.copy()
                if upd < warmup_updates and not env._is_shielded and not env._called_experts:
                    rollout_mask[ACTION_ABSTAIN] = False
                obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
                mask_t = torch.as_tensor(rollout_mask, dtype=torch.bool, device=device).unsqueeze(0)
                with torch.no_grad():
                    logits, val = net(obs_t, mask_t)
                    dist = Categorical(logits=logits)
                    act_t = dist.sample()
                    logp_t = dist.log_prob(act_t)

                act = int(act_t.item())
                nxt_obs, rew, done, info = env.step(act)
                traj_obs.append(obs)
                traj_masks.append(rollout_mask)
                traj_acts.append(act)
                traj_logps.append(float(logp_t.item()))
                traj_vals.append(float(val.item()))
                traj_rews.append(float(rew))
                traj_dones.append(1.0 if done else 0.0)

                obs = nxt_obs
                mask = info["action_mask"]

            ep_rewards.append(sum(traj_rews))

            # GAE backward pass per episode
            next_val = 0.0
            gae = 0.0
            adv_rev: list[float] = []
            ret_rev: list[float] = []
            for t_idx in range(len(traj_rews) - 1, -1, -1):
                non_term = 1.0 - traj_dones[t_idx]
                delta = traj_rews[t_idx] + gamma * next_val * non_term - traj_vals[t_idx]
                gae = delta + gamma * gae_lambda * non_term * gae
                adv_rev.append(gae)
                ret_rev.append(gae + traj_vals[t_idx])
                next_val = traj_vals[t_idx]

            ep_obs.extend(traj_obs)
            ep_masks.extend(traj_masks)
            ep_acts.extend(traj_acts)
            ep_logps.extend(traj_logps)
            ep_advs.extend(reversed(adv_rev))
            ep_rets.extend(reversed(ret_rev))

        reward_history.append(float(np.mean(ep_rewards)))

        b_obs = torch.as_tensor(np.stack(ep_obs, axis=0), dtype=torch.float32, device=device)
        b_masks = torch.as_tensor(np.stack(ep_masks, axis=0), dtype=torch.bool, device=device)
        b_acts = torch.as_tensor(ep_acts, dtype=torch.int64, device=device)
        b_old_logps = torch.as_tensor(ep_logps, dtype=torch.float32, device=device)
        b_advs = torch.as_tensor(ep_advs, dtype=torch.float32, device=device)
        b_rets = torch.as_tensor(ep_rets, dtype=torch.float32, device=device)
        if b_advs.numel() > 1:
            b_advs = (b_advs - b_advs.mean()) / (b_advs.std(unbiased=False) + 1e-8)

        n_steps = int(b_obs.shape[0])
        net.train()
        for _ in range(ppo_epochs):
            perm = torch.randperm(n_steps, device=device)
            for start in range(0, n_steps, minibatch_size):
                mb = perm[start : start + minibatch_size]
                logits, values = net(b_obs[mb], b_masks[mb])
                dist = Categorical(logits=logits)
                new_logps = dist.log_prob(b_acts[mb])
                entropy = dist.entropy().mean()

                ratio = torch.exp(new_logps - b_old_logps[mb])
                surr1 = ratio * b_advs[mb]
                surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * b_advs[mb]
                policy_loss = -torch.min(surr1, surr2).mean()
                value_loss = nn.functional.mse_loss(values, b_rets[mb])
                loss = policy_loss + val_coef * value_loss - ent_coef * entropy

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), max_grad_norm)
                optimizer.step()

    net.eval()
    elapsed_sec = time.perf_counter() - t0
    stats = {
        "seed": int(seed),
        "bc_warmup_epochs": bc_epochs,
        "bc_final_loss": bc_final_loss,
        "updates": updates,
        "train_pool_size": len(train_pool),
        "synthetic_perturbations": len(synth_rows),
        "initial_mean_reward": reward_history[0],
        "final_mean_reward": reward_history[-1],
        "elapsed_seconds": elapsed_sec,
        "device": device,
    }
    return net, stats


def _precompute_val_cache(
    records: list[dict[str, Any]],
    experts: dict[str, ExpertAdapter],
    core_calibrator: dict[str, Any] | None,
    multimodal_calibrator: dict[str, Any] | None,
) -> tuple[list[dict[str, dict[str, Any]]], list[dict[str, tuple[Any, Any, float, bool]]]]:
    """Evaluate validation_eval once per expert to share across fair tuning grids."""
    env_cache: list[dict[str, dict[str, Any]]] = []
    xgb_cache: list[dict[str, tuple[Any, Any, float, bool]]] = []
    for rec in records:
        per_env: dict[str, dict[str, Any]] = {}
        per_xgb: dict[str, tuple[Any, Any, float, bool]] = {}
        for eid in EXPERT_ORDER:
            adapter = experts.get(eid)
            if adapter is None:
                continue
            try:
                res = adapter.answer(rec["id"], rec["prompt"])
                chk = verify_inference_result(rec["prompt"], res)
                cal_conf = _resolve_calibrated_confidence(
                    eid, res, chk, core_calibrator, multimodal_calibrator
                )
                per_xgb[eid] = (res, chk, float(cal_conf), res.status == "error")
                per_env[eid] = {
                    "status": res.status,
                    "model_version": res.model_version,
                    "answer": res.answer,
                    "raw_confidence": (
                        float(res.raw_confidence) if res.raw_confidence is not None else None
                    ),
                    "calibrated_confidence": float(cal_conf),
                    "verify_status": chk.status,
                    "verify_strength": chk.strength,
                    "active_parameters": int(res.metadata.get("active_parameters", 0)),
                    "latency_ms": float(res.latency_ms) if res.latency_ms is not None else None,
                }
            except Exception:
                per_xgb[eid] = (None, None, 0.0, True)
                per_env[eid] = {
                    "status": "error",
                    "model_version": "error-fallback",
                    "answer": None,
                    "raw_confidence": None,
                    "calibrated_confidence": 0.0,
                    "verify_status": "not_applicable",
                    "verify_strength": "none",
                    "active_parameters": 0,
                    "latency_ms": None,
                }
        env_cache.append(per_env)
        xgb_cache.append(per_xgb)
    return env_cache, xgb_cache


def _score_policy_on_val(
    policy: NumpyActorCriticPolicy,
    env: OrchestrationEnv,
    val_records: list[dict[str, Any]],
    val_env_cache: list[dict[str, dict[str, Any]]],
    abstain_threshold: float,
) -> dict[str, float]:
    rewards: list[float] = []
    costs: list[float] = []
    calls: list[int] = []
    valid_correct: list[int] = []
    corrupt_iso = 0
    corrupt_tot = 0

    for rec, cached in zip(val_records, val_env_cache, strict=True):
        obs, mask = env.reset(rec, cached_outcomes=cached, compute_reward=True)
        done = False
        info: dict[str, Any] = {}
        while not done:
            act = policy.act(obs, mask, abstain_threshold=abstain_threshold)
            obs, rew, done, info = env.step(act)
            mask = info["action_mask"]
        rewards.append(float(rew))
        costs.append(float(info["cum_cost"]))
        calls.append(int(info["calls_used"]))
        if info["is_corrupt"]:
            corrupt_tot += 1
            if info["final_status"] in {"abstain", "error"}:
                corrupt_iso += 1
        else:
            valid_correct.append(int(info["is_correct"]))

    return {
        "mean_reward": float(np.mean(rewards)) if rewards else 0.0,
        "mean_cost": float(np.mean(costs)) if costs else 0.0,
        "calls_per_request": float(np.mean(calls)) if calls else 0.0,
        "task_accuracy": float(np.mean(valid_correct)) if valid_correct else 0.0,
        "corrupt_fault_isolation_rate": (
            float(corrupt_iso) / float(corrupt_tot) if corrupt_tot else 1.0
        ),
    }


def train_rl_orchestrator(
    config_path: Path,
    root: Path,
    *,
    environment: str = "orchestration-v1",
    experts: dict[str, ExpertAdapter] | None = None,
    core_calibrator: dict[str, Any] | None = None,
    multimodal_calibrator: dict[str, Any] | None = None,
    router_v4_artifact: dict[str, Any] | None = None,
    require_real_checkpoints: bool = False,
    overwrite_cache: bool = False,
) -> dict[str, Any]:
    """Train cache -> XGBoost -> 3-seed masked PPO -> validation_eval selection & live report."""
    from hai.reinforcement.evaluate import evaluate_rl_orchestration

    if environment != "orchestration-v1":
        raise ReinforcementError(f"unsupported RL environment: {environment!r}")

    cfg = load_rl_config(config_path)
    ctx = load_benchmark_and_calibrators(
        cfg,
        root,
        experts=experts,
        core_calibrator=core_calibrator,
        multimodal_calibrator=multimodal_calibrator,
        require_real_checkpoints=require_real_checkpoints,
    )
    manifest = ctx["manifest"]
    pool = ctx["experts"]
    train_sha = str(manifest["splits"]["train"]["sha256"])
    val_eval_records = read_multimodal_split(root, manifest, "validation_eval")

    cache_info = build_orchestration_cache(
        cfg,
        root,
        split="train",
        experts=pool,
        core_calibrator=ctx["core_calibrator"],
        multimodal_calibrator=ctx["multimodal_calibrator"],
        require_real_checkpoints=require_real_checkpoints,
        overwrite=overwrite_cache,
    )
    train_cache_rows, feat_mean, feat_std, _ = load_orchestration_cache(root / cfg["output_dir"])

    val_env_cache, val_xgb_cache = _precompute_val_cache(
        val_eval_records, pool, ctx["core_calibrator"], ctx["multimodal_calibrator"]
    )

    xgb_summary = train_xgboost_router(
        cfg,
        root,
        train_cache_rows=train_cache_rows,
        feature_mean=feat_mean,
        feature_std=feat_std,
        val_eval_records=val_eval_records,
        experts=pool,
        core_calibrator=ctx["core_calibrator"],
        multimodal_calibrator=ctx["multimodal_calibrator"],
        train_split_sha256=train_sha,
        val_live_cache=val_xgb_cache,
    )

    val_env = OrchestrationEnv(
        cfg,
        feat_mean,
        feat_std,
        experts=pool,
        core_calibrator=ctx["core_calibrator"],
        multimodal_calibrator=ctx["multimodal_calibrator"],
    )

    rl_dir = root / cfg["rl_output_dir"]
    seeds = [int(s) for s in cfg["seeds"]]
    thresh_grid = [float(v) for v in cfg["rl_abstain_threshold_grid"]]
    seed_records: list[dict[str, Any]] = []
    best_key = (float("-inf"), float("-inf"))
    best_net: Any = None
    best_seed = seeds[0]
    best_thresh = thresh_grid[0]

    for seed in seeds:
        net, ppo_stats = train_ppo_seed(
            cfg,
            train_cache_rows,
            feat_mean,
            feat_std,
            seed,
            available_experts=set(pool),
            device="cpu",
        )
        np_policy = NumpyActorCriticPolicy(net.export_numpy_weights(), feat_mean, feat_std)
        seed_dir = rl_dir / f"seed-{seed}"
        save_rl_policy_artifacts(
            net,
            feat_mean,
            feat_std,
            {
                "router_id": "rl-router-v1",
                "seed": seed,
                "train_split_sha256": train_sha,
                "ppo_stats": ppo_stats,
                "leakage_free": True,
            },
            seed_dir,
        )

        best_seed_score = (float("-inf"), float("-inf"))
        best_seed_thresh = thresh_grid[0]
        best_seed_metrics: dict[str, float] = {}
        for thresh in thresh_grid:
            metrics = _score_policy_on_val(
                np_policy, val_env, val_eval_records, val_env_cache, thresh
            )
            key = (metrics["mean_reward"], -metrics["mean_cost"])
            if key > best_seed_score:
                best_seed_score = key
                best_seed_thresh = thresh
                best_seed_metrics = metrics
        seed_records.append(
            {
                "seed": seed,
                "ppo_stats": ppo_stats,
                "best_abstain_threshold": best_seed_thresh,
                "validation_metrics": best_seed_metrics,
            }
        )
        if best_seed_score > best_key:
            best_key = best_seed_score
            best_net = net
            best_seed = seed
            best_thresh = best_seed_thresh

    promoted_meta = {
        "router_id": "rl-router-v1",
        "selected_seed": best_seed,
        "abstain_threshold": best_thresh,
        "seeds_evaluated": seed_records,
        "train_split_sha256": train_sha,
        "cache_sha256": cache_info["cache_sha256"],
        "leakage_free": True,
    }
    rl_hashes = save_rl_policy_artifacts(best_net, feat_mean, feat_std, promoted_meta, rl_dir)

    val_eval_report = evaluate_rl_orchestration(
        config_path,
        root,
        environment=environment,
        split="validation",
        against=("static", "router-v4", "xgboost", "all-experts"),
        experts=pool,
        core_calibrator=ctx["core_calibrator"],
        multimodal_calibrator=ctx["multimodal_calibrator"],
        router_v4_artifact=router_v4_artifact,
        require_real_checkpoints=require_real_checkpoints,
    )

    return {
        "environment": environment,
        "cache": cache_info,
        "xgboost": xgb_summary,
        "rl_router": {
            "artifact_dir": str(rl_dir),
            "selected_seed": best_seed,
            "abstain_threshold": best_thresh,
            "seeds_evaluated": seed_records,
            **rl_hashes,
        },
        "validation_evaluation": {
            "report_path": val_eval_report["report_path"],
            "report_sha256": val_eval_report["report_sha256"],
            "gate_evaluation": val_eval_report["gate_evaluation"],
            "promotion_decision": val_eval_report["promotion_decision"],
        },
    }
