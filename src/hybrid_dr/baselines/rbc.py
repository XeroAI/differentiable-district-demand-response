"""Rule-based controller baseline (CityLearn-style RBC)."""

from __future__ import annotations

import numpy as np


class RuleBasedController:
    """Peak-shaving and PV self-consumption heuristics."""

    def select_actions(self, obs: list[np.ndarray], num_households: int) -> list[np.ndarray]:
        agg_obs = obs[0]
        peak_ratio = agg_obs[5]
        price_norm = agg_obs[2]

        if peak_ratio > 0.85 or price_norm > 0.5:
            price_mult = -0.5
            incentive = 0.8
        elif price_norm < 0.25:
            price_mult = 0.3
            incentive = 0.1
        else:
            price_mult = 0.0
            incentive = 0.3

        actions = [np.array([price_mult, incentive], dtype=np.float32)]
        for i in range(num_households):
            hh = obs[i + 1]
            soc = hh[1]
            flex = hh[6]
            pv = hh[5]
            if price_norm > 0.45:
                ess = -0.6 if soc > 0.2 else 0.0
                shift = 0.7
            elif pv > 0.3 and soc < 0.9:
                ess = 0.8
                shift = -0.2
            else:
                ess = 0.0
                shift = 0.1 * flex
            actions.append(np.array([ess, np.clip(shift, -1, 1)], dtype=np.float32))
        return actions
