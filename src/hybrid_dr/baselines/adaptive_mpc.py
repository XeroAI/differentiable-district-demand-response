"""Adaptive heuristic baseline (MPC-inspired; not a solver-based MPC)."""

from __future__ import annotations

import numpy as np


class AdaptiveMPC:
    """
    Myopic rule-based controller with adaptive price/peak weights.

    Despite the historical class name, this is *not* a receding-horizon MPC:
    ``horizon`` is unused, there is no forecast model or numerical solver, and
    forecast-error observations are ignored. Household ESS/shift rules are
    algebraic functions of the current observation only. Cited as an
    MPC-inspired heuristic baseline, not as LearnAMR-equivalent control.
    """

    def __init__(self, horizon: int = 4):
        self.horizon = horizon  # retained for API compatibility; unused
        self.price_weight = 1.0
        self.peak_weight = 0.5

    def select_actions(self, obs: list[np.ndarray], num_households: int) -> list[np.ndarray]:
        agg = obs[0]
        peak_ratio = agg[5]
        price_norm = agg[2]

        # Adaptive weight update on current peak ratio only
        if peak_ratio > 0.9:
            self.peak_weight = min(1.5, self.peak_weight + 0.05)
        else:
            self.peak_weight = max(0.3, self.peak_weight - 0.02)

        price_mult = np.clip(-0.4 * price_norm * self.price_weight, -0.8, 0.5)
        incentive = np.clip(self.peak_weight * peak_ratio, 0.0, 1.0)
        actions = [np.array([price_mult, incentive], dtype=np.float32)]

        for i in range(num_households):
            hh = obs[i + 1]
            soc, comfort, pv = hh[1], hh[2], hh[5]
            load = hh[0]
            target_import = max(0.0, 0.7 - 0.3 * price_norm)
            ess = np.clip((target_import - load + pv) * 0.5, -1, 1)
            if soc < 0.15 and ess < 0:
                ess = 0.0
            if soc > 0.95 and ess > 0:
                ess = 0.0
            shift = np.clip(0.4 * price_norm - 0.2 * comfort, -0.5, 0.8)
            actions.append(np.array([ess, shift], dtype=np.float32))
        return actions
