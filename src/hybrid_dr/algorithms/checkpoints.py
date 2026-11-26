"""Save / load trained RL agents for Path-2 transfer and settlement studies."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from hybrid_dr.algorithms.attention_maddpg import AttentionMADDPG
from hybrid_dr.algorithms.ddpg import SingleAgentDDPG
from hybrid_dr.algorithms.maddpg import MADDPG


def save_agent(
    path: str | Path,
    agent: Any,
    algorithm: str,
    meta: dict[str, Any] | None = None,
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "algorithm": algorithm,
        "meta": meta or {},
    }
    if algorithm in {"attention_maddpg", "maddpg"}:
        payload["obs_dims"] = list(agent.obs_dims)
        payload["act_dims"] = list(agent.act_dims)
        payload["actors"] = [ac.state_dict() for ac in agent.actors]
        payload["target_actors"] = [ac.state_dict() for ac in agent.target_actors]
        payload["critic"] = agent.critic.state_dict()
        payload["target_critic"] = agent.target_critic.state_dict()
        payload["train_cfg"] = {
            "gamma": agent.gamma,
            "tau": agent.tau,
            "actor_lr": 3e-4,
            "critic_lr": 3e-4,
            "buffer_size": getattr(agent.buffer, "capacity", 50000)
            if hasattr(agent, "buffer")
            else 50000,
        }
        if algorithm == "attention_maddpg":
            attn = (meta or {}).get("attention_critic") or {
                "d_model": getattr(agent.critic, "d_model", 64),
                "n_heads": 4,
                "n_layers": 2,
                "history_len": getattr(agent.critic, "history_len", 8),
            }
            payload["train_cfg"]["attention_critic"] = attn
            payload["meta"]["attention_critic"] = attn
    elif algorithm == "ddpg":
        obs_dim = int(agent.actor.net[0].in_features)
        act_dim = int(agent.actor.net[-2].out_features)
        payload["obs_dim"] = obs_dim
        payload["act_dim"] = act_dim
        payload["actors"] = agent.actor.state_dict()
        payload["target_actors"] = agent.target_actor.state_dict()
        payload["critic"] = agent.critic.state_dict()
        payload["target_critic"] = agent.target_critic.state_dict()
        payload["train_cfg"] = {"gamma": agent.gamma, "tau": agent.tau}
    else:
        raise ValueError(f"Unsupported algorithm for checkpoint: {algorithm}")

    torch.save(payload, path)
    return path


def load_agent(
    path: str | Path,
    algorithm: str | None = None,
    train_cfg: dict[str, Any] | None = None,
    device: str | None = None,
    obs_dims: list[int] | None = None,
    act_dims: list[int] | None = None,
) -> Any:
    path = Path(path)
    payload = torch.load(path, map_location="cpu", weights_only=False)
    algorithm = algorithm or payload["algorithm"]
    cfg = {**(payload.get("train_cfg") or {}), **(train_cfg or {})}
    if device:
        cfg["device"] = device

    if algorithm == "attention_maddpg":
        odims = obs_dims or payload["obs_dims"]
        adims = act_dims or payload["act_dims"]
        if "attention_critic" not in cfg:
            cfg["attention_critic"] = payload.get("train_cfg", {}).get("attention_critic", {})
        agent = AttentionMADDPG(odims, adims, cfg, device=device)
        for i, sd in enumerate(payload["actors"]):
            agent.actors[i].load_state_dict(sd)
            agent.target_actors[i].load_state_dict(payload["target_actors"][i])
        agent.critic.load_state_dict(payload["critic"])
        agent.target_critic.load_state_dict(payload["target_critic"])
        return agent

    if algorithm == "maddpg":
        odims = obs_dims or payload["obs_dims"]
        adims = act_dims or payload["act_dims"]
        agent = MADDPG(odims, adims, cfg, device=device)
        for i, sd in enumerate(payload["actors"]):
            agent.actors[i].load_state_dict(sd)
            agent.target_actors[i].load_state_dict(payload["target_actors"][i])
        agent.critic.load_state_dict(payload["critic"])
        agent.target_critic.load_state_dict(payload["target_critic"])
        return agent

    if algorithm == "ddpg":
        if obs_dims is not None and act_dims is not None:
            obs_dim = int(sum(obs_dims))
            act_dim = int(sum(act_dims))
        else:
            obs_dim = int(payload["obs_dim"])
            act_dim = int(payload["act_dim"])
        agent = SingleAgentDDPG(obs_dim, act_dim, cfg, device=device)
        agent.actor.load_state_dict(payload["actors"])
        agent.target_actor.load_state_dict(payload["target_actors"])
        agent.critic.load_state_dict(payload["critic"])
        agent.target_critic.load_state_dict(payload["target_critic"])
        return agent

    raise ValueError(f"Unsupported algorithm for checkpoint: {algorithm}")
