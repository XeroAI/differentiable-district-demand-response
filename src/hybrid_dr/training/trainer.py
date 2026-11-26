"""Training and evaluation utilities."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

import numpy as np
import yaml

from hybrid_dr.algorithms.attention_maddpg import AttentionMADDPG
from hybrid_dr.algorithms.ddpg import SingleAgentDDPG
from hybrid_dr.algorithms.maddpg import MADDPG
from hybrid_dr.algorithms.mappo import MAPPO
from hybrid_dr.baselines.adaptive_mpc import AdaptiveMPC
from hybrid_dr.baselines.forecast_only import ForecastOnlyController
from hybrid_dr.baselines.rbc import RuleBasedController
from hybrid_dr.baselines.short_horizon_mpc import ShortHorizonMPC
from hybrid_dr.data.aemo_prices import load_price_series
from hybrid_dr.utils.device import get_device, print_device_info
from hybrid_dr.env.district_env import EnvConfig, HybridDRDistrictEnv


def load_config(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _resolve_aggregator_objective(
    config: dict[str, Any], aggregator_objective: str | None
) -> str:
    if aggregator_objective is not None:
        return str(aggregator_objective)
    env_cfg = config.get("environment", {}) or {}
    return str(env_cfg.get("aggregator_objective", "default") or "default")


def build_env(
    config: dict[str, Any],
    seed: int,
    dr_mode: str | None = None,
    backend: str | None = None,
    fix_alpha: float | None = None,
    incentive_ref: str | None = None,
    aggregator_objective: str | None = None,
) -> HybridDRDistrictEnv:
    backend = backend or config.get("experiment", {}).get("backend", "custom")
    agg_obj = _resolve_aggregator_objective(config, aggregator_objective)
    if backend == "citylearn":
        from hybrid_dr.env.citylearn_env import CITYLEARN_AVAILABLE, HybridDRCityLearnEnv

        if not CITYLEARN_AVAILABLE:
            raise ImportError("CityLearn backend requested but citylearn is not installed.")
        env_cfg = config.get("environment", {})
        if dr_mode:
            env_cfg = {**env_cfg, "dr_mode": dr_mode}
        ec = EnvConfig(
            num_households=env_cfg.get("num_households", 3),
            episode_steps=env_cfg.get("episode_steps", 48),
            max_grid_import_kw=env_cfg.get("max_grid_import_kw", 50.0),
            comfort_tolerance=env_cfg.get("comfort_tolerance", 0.15),
            pv_capacity_kw=env_cfg.get("pv_capacity_kw", 8.0),
            ess_capacity_kwh=env_cfg.get("ess_capacity_kwh", 13.5),
            ess_max_power_kw=env_cfg.get("ess_max_power_kw", 5.0),
            dr_mode=env_cfg.get("dr_mode", "hybrid"),
            price_forecast_error=env_cfg.get("uncertainty", {}).get("price_forecast_error", 0.08),
            pv_forecast_error=env_cfg.get("uncertainty", {}).get("pv_forecast_error", 0.12),
            occupancy_noise=env_cfg.get("uncertainty", {}).get("occupancy_noise", 0.05),
            reward_weights=config.get("reward_weights"),
            peak_target_kw=env_cfg.get("peak_target_kw"),
            fix_alpha=fix_alpha if fix_alpha is not None else env_cfg.get("fix_alpha"),
            incentive_ref=incentive_ref
            if incentive_ref is not None
            else env_cfg.get("incentive_ref", "running_peak"),
            physics_version=env_cfg.get("physics_version", "legacy"),
            ess_eta_c=env_cfg.get("ess_eta_c", 1.0),
            ess_eta_d=env_cfg.get("ess_eta_d", 1.0),
            flex_mode=env_cfg.get("flex_mode", "curtail"),
            served_energy_floor=env_cfg.get("served_energy_floor"),
            served_energy_penalty=env_cfg.get("served_energy_penalty", 2.0),
            deferred_end_penalty=env_cfg.get("deferred_end_penalty", 1.0),
            aggregator_objective=agg_obj,
            actuate_cooling=bool(env_cfg.get("actuate_cooling", False)),
        )
        cl_cfg = config.get("citylearn", {})
        return HybridDRCityLearnEnv(
            config=ec,
            seed=seed,
            schema=cl_cfg.get("schema", "citylearn_challenge_2023_phase_2_local_evaluation"),
            simulation_end_time_step=cl_cfg.get("simulation_end_time_step", 24),
        )

    env_cfg = config.get("environment", {})
    if dr_mode:
        env_cfg = {**env_cfg, "dr_mode": dr_mode}
    ec = EnvConfig(
        num_households=env_cfg.get("num_households", 5),
        episode_steps=env_cfg.get("episode_steps", 48),
        max_grid_import_kw=env_cfg.get("max_grid_import_kw", 50.0),
        comfort_tolerance=env_cfg.get("comfort_tolerance", 0.15),
        pv_capacity_kw=env_cfg.get("pv_capacity_kw", 8.0),
        ess_capacity_kwh=env_cfg.get("ess_capacity_kwh", 13.5),
        ess_max_power_kw=env_cfg.get("ess_max_power_kw", 5.0),
        dr_mode=env_cfg.get("dr_mode", "hybrid"),
        price_forecast_error=env_cfg.get("uncertainty", {}).get("price_forecast_error", 0.08),
        pv_forecast_error=env_cfg.get("uncertainty", {}).get("pv_forecast_error", 0.12),
        occupancy_noise=env_cfg.get("uncertainty", {}).get("occupancy_noise", 0.05),
        reward_weights=config.get("reward_weights"),
        peak_target_kw=env_cfg.get("peak_target_kw"),
        fix_alpha=fix_alpha if fix_alpha is not None else env_cfg.get("fix_alpha"),
        incentive_ref=incentive_ref
        if incentive_ref is not None
        else env_cfg.get("incentive_ref", "running_peak"),
        physics_version=env_cfg.get("physics_version", "legacy"),
        ess_eta_c=env_cfg.get("ess_eta_c", 1.0),
        ess_eta_d=env_cfg.get("ess_eta_d", 1.0),
        flex_mode=env_cfg.get("flex_mode", "curtail"),
        served_energy_floor=env_cfg.get("served_energy_floor"),
        served_energy_penalty=env_cfg.get("served_energy_penalty", 2.0),
        deferred_end_penalty=env_cfg.get("deferred_end_penalty", 1.0),
        aggregator_objective=agg_obj,
    )
    prices = load_price_series(config)
    return HybridDRDistrictEnv(prices=prices, config=ec, seed=seed)


def run_episode(env: HybridDRDistrictEnv, policy_fn: Callable, train: bool = False) -> dict[str, float]:
    obs = env.reset()
    done = False
    while not done:
        actions = policy_fn(obs)
        obs, _, done, _ = env.step(actions)
    return env.episode_summary()


def make_rl_policy(agent, algorithm: str, noise: float = 0.1):
    def policy(obs):
        if algorithm == "mappo":
            actions, lps = agent.select_actions(obs)
            agent._last_log_probs = lps
            return actions
        if algorithm == "ddpg":
            flat_obs = np.concatenate(obs).astype(np.float32)
            flat_act = agent.select_action(flat_obs, noise_scale=noise)
            return _unflatten_actions(flat_act, env_dims=None, obs=obs, act_dims=list(env.action_dims))
        return agent.select_actions(obs, noise_scale=noise)

    return policy


def _unflatten_actions(
    flat_act: np.ndarray,
    env_dims,
    obs: list[np.ndarray],
    act_dims: list[int] | None = None,
) -> list[np.ndarray]:
    # Prefer explicit act_dims (supports CityLearn 3-D household actions).
    if act_dims is not None:
        expected = int(sum(act_dims))
        if len(flat_act) < expected:
            flat_act = np.resize(flat_act, expected)
        actions = []
        idx = 0
        for d in act_dims:
            actions.append(flat_act[idx : idx + d].astype(np.float32))
            idx += d
        return actions
    # Legacy layout: agg(2) + hh(2)*N
    n = len(obs) - 1
    expected = 2 + 2 * n
    if len(flat_act) < expected:
        flat_act = np.resize(flat_act, expected)
    actions = [flat_act[:2].astype(np.float32)]
    idx = 2
    for _ in range(n):
        actions.append(flat_act[idx : idx + 2].astype(np.float32))
        idx += 2
    return actions


def train_rl(
    algorithm: str,
    config: dict[str, Any],
    seed: int,
    dr_mode: str = "hybrid",
    use_attention: bool = True,
    device: str | None = None,
    run_label: str | None = None,
    show_progress: bool = False,
    fix_alpha: float | None = None,
    incentive_ref: str | None = None,
    aggregator_objective: str | None = None,
) -> tuple[Any, list[dict]]:
    np.random.seed(seed)
    env = build_env(
        config,
        seed=seed,
        dr_mode=dr_mode,
        fix_alpha=fix_alpha,
        incentive_ref=incentive_ref,
        aggregator_objective=aggregator_objective,
    )
    train_cfg = {**config.get("training", {}), **config.get("attention_critic", {})}
    train_cfg["attention_critic"] = config.get("attention_critic", {})
    if device is None:
        device = str(get_device())
    train_cfg["device"] = device
    obs_dims = env.observation_dims
    act_dims = env.action_dims

    if algorithm == "attention_maddpg":
        agent = AttentionMADDPG(obs_dims, act_dims, train_cfg, device=device)
    elif algorithm == "maddpg":
        agent = MADDPG(obs_dims, act_dims, train_cfg, device=device)
    elif algorithm == "mappo":
        agent = MAPPO(obs_dims, act_dims, train_cfg, device=device)
    elif algorithm == "ddpg":
        flat_obs = sum(obs_dims)
        flat_act = sum(act_dims)
        agent = SingleAgentDDPG(flat_obs, flat_act, train_cfg, device=device)
    else:
        raise ValueError(f"Unknown algorithm: {algorithm}")

    episodes = config.get("training", {}).get("total_episodes", 200)
    batch_size = config.get("training", {}).get("batch_size", 128)
    warmup = config.get("training", {}).get("warmup_steps", 1000)
    eval_interval = config.get("training", {}).get("eval_interval", 20)
    history = []
    global_step = 0

    prefix = f"[{run_label}] " if run_label else ""
    if show_progress:
        print(
            f"{prefix}Training {algorithm} | episodes: 0/{episodes} | seed: {seed} | dr_mode: {dr_mode}",
            flush=True,
        )

    for ep in range(episodes):
        obs = env.reset(seed=seed + ep)
        done = False
        ep_reward = 0.0
        while not done:
            if algorithm == "ddpg":
                flat_obs = np.concatenate(obs).astype(np.float32)
                noise = max(0.05, 0.2 - ep / episodes * 0.15)
                flat_act = agent.select_action(flat_obs, noise_scale=noise)
                actions = _unflatten_actions(flat_act, None, obs, act_dims=list(act_dims))
            elif algorithm == "mappo":
                actions, log_probs = agent.select_actions(obs)
            else:
                noise = max(0.05, 0.2 - ep / episodes * 0.15)
                actions = agent.select_actions(obs, noise_scale=noise)

            next_obs, rewards, done, _ = env.step(actions)
            ep_reward += float(np.mean(rewards))

            if algorithm == "mappo":
                agent.store(obs, actions, log_probs, float(rewards[0]), done)
            elif algorithm == "ddpg":
                agent.store(
                    np.concatenate(obs),
                    np.concatenate(actions),
                    float(rewards[0]),
                    np.concatenate(next_obs),
                    done,
                )
            else:
                agent.store(obs, actions, rewards, next_obs, done)

            obs = next_obs
            global_step += 1

            if algorithm in ("attention_maddpg", "maddpg", "ddpg") and global_step > warmup:
                agent.update(batch_size)
            elif algorithm == "mappo" and done:
                agent.update()

        ep_num = ep + 1
        if show_progress and (ep_num % 10 == 0 or ep_num == episodes or ep_num % eval_interval == 0):
            pct = 100.0 * ep_num / episodes
            summary = env.episode_summary()
            print(
                f"{prefix}Episode {ep_num}/{episodes} ({pct:.0f}%) | "
                f"reward: {ep_reward:.2f} | cost: {summary['total_cost']:.2f} | "
                f"peak: {summary['peak_demand_kw']:.2f} kW",
                flush=True,
            )

        if ep_num % eval_interval == 0:
            summary = env.episode_summary()
            history.append({"episode": ep_num, "reward": ep_reward, **summary})

    if show_progress:
        print(f"{prefix}Finished {episodes}/{episodes} episodes.")

    return agent, history


def evaluate_baseline(
    name: str,
    config: dict[str, Any],
    seed: int,
    dr_mode: str = "hybrid",
    fix_alpha: float | None = None,
    incentive_ref: str | None = None,
    aggregator_objective: str | None = None,
) -> dict[str, float]:
    env = build_env(
        config,
        seed=seed,
        dr_mode=dr_mode,
        fix_alpha=fix_alpha,
        incentive_ref=incentive_ref,
        aggregator_objective=aggregator_objective,
    )
    n = env.config.num_households

    if name == "rbc":
        ctrl = RuleBasedController()
        policy = lambda obs: ctrl.select_actions(obs, n)
    elif name == "adaptive_mpc":
        ctrl = AdaptiveMPC()
        policy = lambda obs: ctrl.select_actions(obs, n)
    elif name in {"short_horizon_mpc", "mpc", "receding_mpc"}:
        env_cfg = config.get("environment", {})
        ctrl = ShortHorizonMPC(
            horizon=int(env_cfg.get("mpc_horizon", 6)),
            ess_capacity_kwh=float(env_cfg.get("ess_capacity_kwh", 13.5)),
            ess_max_power_kw=float(env_cfg.get("ess_max_power_kw", 5.0)),
            served_floor=float(env_cfg.get("served_energy_floor", 0.90) or 0.90),
            peak_weight=float(env_cfg.get("mpc_peak_weight", 5.0)),
            max_grid_import_kw=float(env_cfg.get("max_grid_import_kw", 50.0)),
            soft_peak_frac=float(env_cfg.get("mpc_soft_peak_frac", 0.85)),
        )
        policy = lambda obs: ctrl.select_actions(obs, n)
    elif name == "forecast_only":
        ctrl = ForecastOnlyController()
        def policy(obs):
            return ctrl.select_actions(obs, n)
        env.reset(seed=seed)
        ctrl.reset()
    else:
        raise ValueError(name)

    summaries = []
    for ep in range(5):
        if name == "forecast_only":
            ctrl.reset()
        env.reset(seed=seed + ep)
        summaries.append(run_episode(env, policy))
    return _aggregate_summaries(summaries)


def evaluate_agent(
    agent,
    algorithm: str,
    config: dict[str, Any],
    seed: int,
    dr_mode: str = "hybrid",
    fix_alpha: float | None = None,
    incentive_ref: str | None = None,
    aggregator_objective: str | None = None,
) -> dict[str, float]:
    env = build_env(
        config,
        seed=seed,
        dr_mode=dr_mode,
        fix_alpha=fix_alpha,
        incentive_ref=incentive_ref,
        aggregator_objective=aggregator_objective,
    )
    summaries = []
    for ep in range(5):
        obs = env.reset(seed=seed + ep)
        done = False
        while not done:
            if algorithm == "ddpg":
                flat_obs = np.concatenate(obs).astype(np.float32)
                flat_act = agent.select_action(flat_obs, noise_scale=0.0)
                actions = _unflatten_actions(
                    flat_act, None, obs, act_dims=list(env.action_dims)
                )
            elif algorithm == "mappo":
                actions, _ = agent.select_actions(obs)
            else:
                actions = agent.select_actions(obs, noise_scale=0.0)
            obs, _, done, _ = env.step(actions)
        summaries.append(env.episode_summary())
    return _aggregate_summaries(summaries)


def _aggregate_summaries(rows: list[dict[str, float]]) -> dict[str, float]:
    keys = rows[0].keys()
    out = {}
    for k in keys:
        sample = rows[0][k]
        if isinstance(sample, str):
            out[k] = sample
            continue
        try:
            vals = np.array([r[k] for r in rows], dtype=np.float32)
        except (TypeError, ValueError):
            continue
        out[k] = float(vals.mean())
        out[f"{k}_std"] = float(vals.std())
    return out


def save_results(results: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
