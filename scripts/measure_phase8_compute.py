#!/usr/bin/env python
"""Phase 8: parameter counts and inference latency for Attention / MADDPG / DDPG."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hybrid_dr.algorithms.attention_maddpg import AttentionMADDPG  # noqa: E402
from hybrid_dr.algorithms.ddpg import SingleAgentDDPG  # noqa: E402
from hybrid_dr.algorithms.maddpg import MADDPG  # noqa: E402
from hybrid_dr.training.trainer import build_env, load_config  # noqa: E402
from hybrid_dr.utils.device import get_device, print_device_info  # noqa: E402


def count_params(module: torch.nn.Module) -> int:
    return int(sum(p.numel() for p in module.parameters() if p.requires_grad))


def agent_param_count(agent, algorithm: str) -> dict:
    if algorithm == "ddpg":
        return {
            "actor": count_params(agent.actor),
            "critic": count_params(agent.critic),
            "total": count_params(agent.actor) + count_params(agent.critic),
        }
    actors = sum(count_params(a) for a in agent.actors)
    critic = count_params(agent.critic)
    return {"actors": actors, "critic": critic, "total": actors + critic}


def timed_inference(agent, algorithm: str, env, n_steps: int = 200) -> dict:
    device = get_device()
    # Warmup
    obs = env.reset(seed=42)
    for _ in range(10):
        if algorithm == "ddpg":
            flat = np.concatenate(obs).astype(np.float32)
            _ = agent.select_action(flat, noise_scale=0.0)
        else:
            _ = agent.select_actions(obs, noise_scale=0.0)
        actions = [np.zeros(d, dtype=np.float32) for d in env.action_dims]
        if algorithm == "ddpg":
            flat = np.concatenate(obs).astype(np.float32)
            flat_act = agent.select_action(flat, noise_scale=0.0)
            # rebuild for step
            from hybrid_dr.training.trainer import _unflatten_actions

            actions = _unflatten_actions(flat_act, None, obs)
        else:
            actions = agent.select_actions(obs, noise_scale=0.0)
        obs, _, done, _ = env.step(actions)
        if done:
            obs = env.reset(seed=42)

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    obs = env.reset(seed=123)
    for _ in range(n_steps):
        if algorithm == "ddpg":
            flat = np.concatenate(obs).astype(np.float32)
            flat_act = agent.select_action(flat, noise_scale=0.0)
            from hybrid_dr.training.trainer import _unflatten_actions

            actions = _unflatten_actions(flat_act, None, obs)
        else:
            actions = agent.select_actions(obs, noise_scale=0.0)
        obs, _, done, _ = env.step(actions)
        if done:
            obs = env.reset(seed=123)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    return {
        "n_steps": n_steps,
        "total_s": elapsed,
        "ms_per_step": 1000.0 * elapsed / n_steps,
    }


def main() -> None:
    print_device_info()
    config = load_config(ROOT / "configs/phase6.yaml")
    env = build_env(config, seed=42)
    obs_dims = env.observation_dims
    act_dims = env.action_dims
    train_cfg = {**config.get("training", {}), **config.get("attention_critic", {})}
    train_cfg["attention_critic"] = config.get("attention_critic", {})
    device = str(get_device())

    agents = {
        "attention_maddpg": AttentionMADDPG(obs_dims, act_dims, train_cfg, device=device),
        "maddpg": MADDPG(obs_dims, act_dims, train_cfg, device=device),
        "ddpg": SingleAgentDDPG(sum(obs_dims), sum(act_dims), train_cfg, device=device),
    }

    out = {
        "phase": 8,
        "device": device,
        "num_agents": len(obs_dims),
        "obs_dims": obs_dims,
        "act_dims": act_dims,
        "methods": {},
    }
    for name, agent in agents.items():
        params = agent_param_count(agent, name)
        latency = timed_inference(agent, name, env, n_steps=200)
        out["methods"][name] = {**params, **latency}
        print(name, params, f"{latency['ms_per_step']:.3f} ms/step")

    path = ROOT / "results" / "phase8_compute.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Wrote", path)


if __name__ == "__main__":
    main()
