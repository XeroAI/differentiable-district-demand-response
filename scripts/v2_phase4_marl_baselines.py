"""Phase 4: model-free learned baselines on the version-2 environment.

Trains DDPG (single flat controller), MADDPG, Attention-MADDPG or MAPPO with the
team reward (negative system cost), using the same chronological split, the
same validation-based model selection and the same held-out test days as the
other version-2 scripts.

Usage:
  python scripts/v2_phase4_marl_baselines.py --track synthetic --algo maddpg --seed 0
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hybrid_dr.algorithms.attention_maddpg import AttentionMADDPG  # noqa: E402
from hybrid_dr.algorithms.ddpg import SingleAgentDDPG  # noqa: E402
from hybrid_dr.algorithms.maddpg import MADDPG  # noqa: E402
from hybrid_dr.algorithms.mappo_v2 import MAPPOv2  # noqa: E402
from hybrid_dr.env.district_env_v2 import DistrictEnvV2, EnvV2Config  # noqa: E402
from hybrid_dr.optim.district_lp import solve_day  # noqa: E402

OUT = ROOT / "results" / "v2"
TRACKS = {
    "synthetic": ROOT / "data" / "aemo_nsw_prices.csv",
    "real_nsw1": ROOT / "data" / "aemo_nsw1_rrp_30min.csv",
}
TEST_SEED = 42
ALGOS = ("ddpg", "maddpg", "attention_maddpg", "mappo")


class FastBuffer:
    """Ring buffer with O(1) random access (same interface as MultiAgentReplayBuffer)."""

    def __init__(self, capacity: int):
        self.capacity, self.data, self.pos = capacity, [], 0

    def add(self, transition) -> None:
        if len(self.data) < self.capacity:
            self.data.append(transition)
        else:
            self.data[self.pos] = transition
        self.pos = (self.pos + 1) % self.capacity

    def __len__(self) -> int:
        return len(self.data)

    def sample(self, batch_size: int):
        return [self.data[i] for i in np.random.randint(0, len(self.data), size=batch_size)]


def split(flat: np.ndarray, dims: list[int]) -> list[np.ndarray]:
    out, k = [], 0
    for d in dims:
        out.append(flat[k:k + d])
        k += d
    return out


class Runner:
    def __init__(self, algo: str, env: DistrictEnvV2, device: str):
        self.algo, self.env = algo, env
        cfg = {"gamma": 0.99, "tau": 0.005, "actor_lr": 3e-4, "critic_lr": 3e-4, "buffer_size": 100000}
        if algo == "ddpg":
            self.agent = SingleAgentDDPG(sum(env.obs_dims), sum(env.act_dims), cfg, device)
        elif algo == "maddpg":
            self.agent = MADDPG(env.obs_dims, env.act_dims, cfg, device)
        elif algo == "attention_maddpg":
            self.agent = AttentionMADDPG(env.obs_dims, env.act_dims, cfg, device)
        else:
            self.agent = MAPPOv2(env.obs_dims, env.act_dims, cfg, "cpu")
        if algo in ("maddpg", "attention_maddpg"):
            self.agent.buffer = FastBuffer(cfg["buffer_size"])

    def act(self, obs, noise: float, train: bool):
        if self.algo == "ddpg":
            flat = self.agent.select_action(np.concatenate(obs), noise_scale=noise)
            return split(flat, self.env.act_dims), flat
        if self.algo == "mappo":
            return self.agent.select_actions(obs, deterministic=not train)
        actions = self.agent.select_actions(obs, noise_scale=noise)
        return actions, None

    def cost(self, day: int, seed: int) -> float:
        obs = self.env.reset(seed=seed, day=day)
        done = False
        while not done:
            actions, _ = self.act(obs, 0.0, train=False)
            obs, _, done, _ = self.env.step(actions)
        return self.env.episode_summary()["system_cost"]

    def snapshot(self):
        a = self.agent
        nets = [a.actor] if self.algo == "ddpg" else list(a.actors)
        return [copy.deepcopy(n.state_dict()) for n in nets]

    def restore(self, snap) -> None:
        a = self.agent
        nets = [a.actor] if self.algo == "ddpg" else list(a.actors)
        for n, s in zip(nets, snap):
            n.load_state_dict(s)


def reference(env, days, seed):
    lp, nc = [], []
    idle = [np.zeros(2)] + [np.array([0.0, -1.0, -1.0]) for _ in range(env.N)]
    for d in days:
        env.reset(seed=seed, day=d)
        lp.append(solve_day(env)["system_cost"])
        done = False
        while not done:
            _, _, done, _ = env.step(idle)
        nc.append(env.episode_summary()["system_cost"])
    return np.array(lp), np.array(nc)


def score(cost, lp, nc) -> dict[str, float]:
    cost = np.asarray(cost)
    return {"cost_mean": float(cost.mean()), "rho_of_sums": float(cost.sum() / lp.sum()),
            "savings_capture_of_sums": float((nc.sum() - cost.sum()) / (nc.sum() - lp.sum())),
            "min_margin_over_lp": float((cost - lp).min())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", choices=list(TRACKS), default="synthetic")
    ap.add_argument("--algo", choices=ALGOS, default="maddpg")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--episodes", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--ppo-episodes", type=int, default=16, help="days per MAPPO update")
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--eval-days", type=int, default=30)
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    prices = pd.read_csv(TRACKS[a.track])["price"].to_numpy(dtype=np.float64)
    env = DistrictEnvV2(prices, EnvV2Config(), seed=0)
    nd = env.num_days
    n_train, n_val = int(round(0.7 * nd)), int(round(0.8 * nd))
    val_days = [int(d) for d in np.linspace(n_train, n_val - 1, a.eval_days).round()]
    test_days = [int(d) for d in np.linspace(n_val, nd - 1, a.eval_days).round()]
    lp_val, nc_val = reference(env, val_days, TEST_SEED + 1)
    lp_test, nc_test = reference(env, test_days, TEST_SEED)
    rng = np.random.default_rng([a.seed, 31])
    run = Runner(a.algo, env, a.device)
    tag = f"{a.track}_{a.algo}_s{a.seed}"

    best, history, t0 = None, [], time.time()
    for ep in range(1, a.episodes + 1):
        obs = env.reset(seed=int(rng.integers(1000, 10**6)), day=int(rng.integers(0, n_train)))
        noise = max(0.05, 0.3 - 0.25 * ep / (0.7 * a.episodes))
        done = False
        while not done:
            actions, extra = run.act(obs, noise, train=True)
            nobs, rewards, done, _ = env.step(actions)
            if a.algo == "ddpg":
                run.agent.store(np.concatenate(obs), extra, float(rewards[0]), np.concatenate(nobs), done)
                run.agent.update(a.batch)
            elif a.algo == "mappo":
                run.agent.store(obs, extra, float(rewards[0]), done)
            else:
                run.agent.store(obs, actions, rewards, nobs, done)
                run.agent.update(a.batch)
            obs = nobs
        if a.algo == "mappo" and ep % a.ppo_episodes == 0:
            run.agent.update()
        if ep % a.eval_every == 0:
            val = score([run.cost(d, TEST_SEED + 1) for d in val_days], lp_val, nc_val)
            history.append({"episode": ep, "val": val})
            print(f"ep {ep}: val capture {val['savings_capture_of_sums']:.3f}  rho {val['rho_of_sums']:.3f}  "
                  f"({time.time() - t0:.0f}s)", flush=True)
            if best is None or val["savings_capture_of_sums"] > best[0]:
                best = (val["savings_capture_of_sums"], ep, run.snapshot())

    run.restore(best[2])
    test = score([run.cost(d, TEST_SEED) for d in test_days], lp_test, nc_test)
    res = {"args": vars(a), "best_episode": best[1], "history": history, "test": test, "test_days": test_days,
           "train_seconds": time.time() - t0}
    (OUT / f"phase4_{tag}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\n== {tag}: TEST (best ep {best[1]}) capture {test['savings_capture_of_sums']:.3f}  "
          f"rho {test['rho_of_sums']:.3f}  cost {test['cost_mean']:.2f}  min margin {test['min_margin_over_lp']:.4f}")


if __name__ == "__main__":
    main()
