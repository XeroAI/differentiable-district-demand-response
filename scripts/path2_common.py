"""Shared helpers for Path-2 C1–C4 experiment scripts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PATH2_DIR = ROOT / "results" / "path2"
CKPT_DIR = PATH2_DIR / "checkpoints"


def ensure_dirs() -> None:
    PATH2_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    for sub in ("c1", "c2", "c3", "c4"):
        (PATH2_DIR / sub).mkdir(parents=True, exist_ok=True)


def write_json(path: Path, obj: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    return path


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def iqm(x: np.ndarray) -> float:
    x = np.sort(np.asarray(x, dtype=float))
    n = len(x)
    if n < 4:
        return float(np.mean(x))
    lo = n // 4
    hi = n - lo
    return float(np.mean(x[lo:hi]))


def boot_iqm(x: np.ndarray, n_boot: int = 5000, seed: int = 0) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    x = np.asarray(x, dtype=float)
    samples = [iqm(rng.choice(x, size=len(x), replace=True)) for _ in range(n_boot)]
    lo, hi = np.quantile(samples, [0.025, 0.975])
    return {
        "iqm": iqm(x),
        "mean": float(np.mean(x)),
        "median": float(np.median(x)),
        "std": float(np.std(x)),
        "iqm_boot_lo": float(lo),
        "iqm_boot_hi": float(hi),
        "n": int(len(x)),
    }


def parse_seeds(s: str) -> list[int]:
    return [int(x) for x in s.split(",") if x.strip()]


def rho(cost: float | None, lp_cost: float | None) -> float | None:
    if cost is None or lp_cost is None or lp_cost <= 0:
        return None
    return float(cost) / float(lp_cost)


DEFAULT_SEEDS_N10 = "11,22,33,42,44,55,66,77,88,99"
