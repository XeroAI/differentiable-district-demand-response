"""Forecast-only baseline: price forecast + rule scheduler."""

from __future__ import annotations

import numpy as np


class ForecastOnlyController:
    """
    Uses exponential smoothing price forecast and fixed scheduling rules.
    Demonstrates that forecasting alone is insufficient for DR optimization.
    """

    def __init__(self, alpha: float = 0.3):
        self.alpha = alpha
        self.price_ema: float | None = None

    def select_actions(self, obs: list[np.ndarray], num_households: int) -> list[np.ndarray]:
        price_norm = obs[0][2]
        if self.price_ema is None:
            self.price_ema = price_norm
        else:
            self.price_ema = self.alpha * price_norm + (1 - self.alpha) * self.price_ema

        high_price = self.price_ema > 0.45
        price_mult = -0.3 if high_price else 0.2
        incentive = 0.0  # price-only forecast path
        actions = [np.array([price_mult, incentive], dtype=np.float32)]

        for i in range(num_households):
            if high_price:
                actions.append(np.array([-0.4, 0.5], dtype=np.float32))
            else:
                actions.append(np.array([0.2, -0.1], dtype=np.float32))
        return actions

    def reset(self) -> None:
        self.price_ema = None
