"""Short-horizon receding MPC with a linear procurement objective.

Unlike AdaptiveMPC (myopic heuristic), this controller solves a small LP each
step with scipy.optimize.linprog over a forecast horizon, then applies the
first-step ESS/flex and aggregator actions.

Phase 10 / Tier strengthening:
- Uses aggregator forecast-error obs to form price forecasts (no artificial ramp).
- Soft peak aligned with env threshold 0.85 * max_grid_import_kw.
- First-step flex mapped as Phase-6 defer (conserving), not pure curtailment.
- Aggregator beta outer loop uses the same [0,1] convention as AdaptiveMPC.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import linprog


class ShortHorizonMPC:
    """
    Receding-horizon district MPC (Phase 9 / Phase 10 strengthened foil).

    - Horizon H (default 6; ablation uses 12/24) with obs-derived forecasts.
    - Intended ESS physics: charging increases import; discharge decreases it.
    - Flex: first-step defer consistent with Phase-6 conserving shift mapping.
    - Soft peak: linear penalty on grid above 0.85 * max_grid_import_kw / N.
    - Aggregator: heuristic outer loop (not in the LP), AdaptiveMPC-compatible.
    """

    def __init__(
        self,
        horizon: int = 6,
        ess_capacity_kwh: float = 13.5,
        ess_max_power_kw: float = 5.0,
        peak_weight: float = 5.0,
        served_floor: float = 0.90,
        max_grid_import_kw: float = 50.0,
        soft_peak_frac: float = 0.85,
    ):
        self.horizon = int(horizon)
        self.ess_capacity_kwh = float(ess_capacity_kwh)
        self.ess_max_power_kw = float(ess_max_power_kw)
        self.peak_weight = float(peak_weight)
        self.served_floor = float(served_floor)
        self.max_grid_import_kw = float(max_grid_import_kw)
        self.soft_peak_frac = float(soft_peak_frac)

    def select_actions(self, obs: list[np.ndarray], num_households: int) -> list[np.ndarray]:
        agg = obs[0]
        price_norm = float(agg[2])
        forecast_err = float(agg[3])
        t_frac = float(agg[4])
        peak_ratio = float(agg[5])

        # Aggregator outer loop — same action convention as AdaptiveMPC:
        # second component in [0,1] maps via env beta = 0.5*(a+1) to [0.5,1].
        price_mult = float(np.clip(-0.4 * price_norm, -0.8, 0.5))
        incentive = float(np.clip(0.5 * peak_ratio + 0.2 * max(0.0, price_norm - 0.3), 0.0, 1.0))
        actions: list[np.ndarray] = [np.array([price_mult, incentive], dtype=np.float32)]

        H = self.horizon
        Pmax = self.ess_max_power_kw
        E = self.ess_capacity_kwh
        n = max(1, int(num_households))

        # Reconstruct true price and forecast from aggregator obs.
        price_true = max(5.0, price_norm * 300.0)
        price_fc = max(5.0, price_true * (1.0 + forecast_err))
        # Mild persistence of forecast level (no artificial +2%/step ramp).
        prices = np.full(H, price_fc, dtype=float)
        # Soft diurnal modulation using normalized time index.
        hour = (t_frac * 48.0) % 48.0 / 2.0
        for t in range(H):
            h = (hour + 0.5 * t) % 24.0
            diurnal = 1.0 + 0.08 * np.sin((h - 8.0) / 24.0 * 2.0 * np.pi)
            prices[t] = max(5.0, price_fc * float(diurnal))

        # Per-household soft peak share — tighter than equal split so independent
        # household LPs do not stack into a 40+ kW district peak.
        peak_thresh = self.soft_peak_frac * self.max_grid_import_kw / n * 0.55

        for i in range(num_households):
            hh = obs[i + 1]
            load0 = max(0.1, float(hh[0]) * 10.0)
            soc0 = float(np.clip(hh[1], 0.0, 1.0))
            pv0 = max(0.0, float(hh[5]) * 10.0)
            flex0 = max(0.05, float(hh[6]) * 5.0)

            loads = np.full(H, load0, dtype=float)
            pvs = np.zeros(H, dtype=float)
            for t in range(H):
                h = (hour + 0.5 * t) % 24.0
                solar = float(np.clip(np.sin((h - 6.0) / 12.0 * np.pi), 0.0, 1.0))
                # Persistence of current PV magnitude with mild diurnal fade/rise.
                pvs[t] = max(0.0, pv0 * (0.7 + 0.3 * solar))

            ess_cmd, defer_cmd = self._solve_household(
                loads=loads,
                pvs=pvs,
                prices=prices,
                soc0=soc0,
                flex=flex0,
                pmax=Pmax,
                capacity=E,
                peak_thresh=peak_thresh,
            )
            ess_a = float(np.clip(ess_cmd / max(Pmax, 1e-6), -1.0, 1.0))
            # Phase-6 conserving: shift_cmd = a * flex * 0.5  => a = defer / (0.5 flex)
            # Positive defer reduces served flex this step (matches _apply_flex).
            shift_a = float(np.clip(defer_cmd / max(0.5 * flex0, 1e-6), 0.0, 1.0))
            actions.append(np.array([ess_a, shift_a], dtype=np.float32))

        return actions

    def _solve_household(
        self,
        *,
        loads: np.ndarray,
        pvs: np.ndarray,
        prices: np.ndarray,
        soc0: float,
        flex: float,
        pmax: float,
        capacity: float,
        peak_thresh: float,
    ) -> tuple[float, float]:
        H = len(loads)
        # Vars per t: charge, discharge, defer, grid, soc, peak_slack  (6)
        n_var = 6 * H
        c = np.zeros(n_var)
        bounds = []
        for t in range(H):
            # First-step defer limited; later steps allow planning defer only.
            defer_cap = flex if t == 0 else min(flex, 0.5 * flex)
            bounds.extend(
                [
                    (0.0, pmax),  # charge
                    (0.0, pmax),  # discharge
                    (0.0, defer_cap),  # defer (Phase-6 positive shift)
                    (0.0, None),  # grid
                    (0.0, 1.0),  # soc
                    (0.0, None),  # peak slack
                ]
            )
            c[6 * t + 3] = float(prices[t]) / 1000.0
            # Soft peak that actually moves the objective (aligned with env peak pen).
            c[6 * t + 5] = self.peak_weight * (0.15 + float(prices[t]) / 500.0)

        A_eq = []
        b_eq = []
        A_ub = []
        b_ub = []

        def vid(t: int, k: int) -> int:
            return 6 * t + k

        for t in range(H):
            # grid >= load - defer - pv + charge - discharge
            row = np.zeros(n_var)
            row[vid(t, 2)] = -1.0  # -defer
            row[vid(t, 0)] = 1.0  # charge
            row[vid(t, 1)] = -1.0  # -discharge
            row[vid(t, 3)] = -1.0  # -grid
            A_ub.append(row)
            b_ub.append(-(loads[t] - pvs[t]))

            # peak_slack >= grid - peak_thresh
            row_p = np.zeros(n_var)
            row_p[vid(t, 3)] = 1.0
            row_p[vid(t, 5)] = -1.0
            A_ub.append(row_p)
            b_ub.append(peak_thresh)

            # SoC dynamics
            row_e = np.zeros(n_var)
            row_e[vid(t, 4)] = 1.0
            row_e[vid(t, 0)] = -1.0 / capacity
            row_e[vid(t, 1)] = 1.0 / capacity
            if t == 0:
                A_eq.append(row_e)
                b_eq.append(soc0)
            else:
                row_e[vid(t - 1, 4)] = -1.0
                A_eq.append(row_e)
                b_eq.append(0.0)

        # Served floor over horizon: sum (load - defer) >= floor * sum load
        row_s = np.zeros(n_var)
        for t in range(H):
            row_s[vid(t, 2)] = 1.0
        A_ub.append(row_s)
        b_ub.append((1.0 - self.served_floor) * float(loads.sum()))

        res = linprog(
            c,
            A_ub=np.asarray(A_ub),
            b_ub=np.asarray(b_ub),
            A_eq=np.asarray(A_eq),
            b_eq=np.asarray(b_eq),
            bounds=bounds,
            method="highs",
        )
        if not res.success:
            ess = -0.3 * pmax if prices[0] > float(np.mean(prices)) else 0.0
            return float(ess), 0.0

        charge0 = float(res.x[0])
        discharge0 = float(res.x[1])
        defer0 = float(res.x[2])
        ess_cmd = charge0 - discharge0
        return ess_cmd, defer0
