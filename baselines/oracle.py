"""
Family 2: Offline Mathematical Optimization (`Oracle` Theoretical Lower Bound).

Solves Problem (P) in Formula 7 of `基础模型_精简定稿.md` (with E_ctrl = 0) to global optimality:
    min_{x(t) in {0,1}, 0 <= p(t) <= x(t)*P_max}  sum_{t=1}^T E_comm(t)
    s.t.  sum_{t=1}^T R(t) * dt >= D_req

Global Optimality Structure:
  1) Because static active power (P_act - P_slp) is uniform across slots while Shannon
     capacity W * log2(1 + gamma(t) * p) is strictly increasing in gamma(t), for any
     fixed number of active slots K in {1, ..., T}, the optimal active slot subset S_K*
     consists of the K slots with the largest channel-to-noise ratios gamma(t).
  2) Over S_K*, minimizing dynamic PA energy is a strictly convex problem whose KKT
     global optimum is clipped water-filling:
         p_K*(t) = clip(nu_K - 1 / gamma(t), 0, P_max),   for t in S_K*
     where water level nu_K is found via bisection to machine precision.
  3) Exhaustively evaluating K = 1, ..., T (77 slots, < 1 ms) guarantees the exact
     mixed-integer global minimum.
"""

from __future__ import annotations

from typing import Any, Dict

import numpy as np

from baselines.base import BasePolicy
from envs.env import LeoDownlinkEnv


class WaterFillingOraclePolicy(BasePolicy):
    """Exact offline KKT water-filling + active-slot cardinality optimization lower bound."""

    is_offline_oracle: bool = True

    def __init__(self, name: str = "Oracle"):
        self.name = name
        self.x_plan: np.ndarray = np.zeros(1, dtype=np.int32)
        self.p_plan: np.ndarray = np.zeros(1, dtype=np.float64)

    def reset(self, obs: np.ndarray, info: Dict[str, Any], env: LeoDownlinkEnv) -> None:
        T = env.T
        dt = env.cfg.dt_sec
        w_hz = env.cfg.bandwidth_hz
        p_max = env.cfg.p_max_w
        eta_pa = env.cfg.pa_efficiency
        p_act = env.cfg.p_act_w
        p_slp = env.cfg.p_slp_w

        # Offline oracle uses exact pass channel sequence h_seq and total demand
        gamma_seq = env.h_seq / env.cfg.noise_power_w
        total_demand_bits = info["d_req_bits"] + float(np.sum(env.arrival_bits_seq))

        if total_demand_bits <= 1e-6:
            self.x_plan = np.zeros(T, dtype=np.int32)
            self.p_plan = np.zeros(T, dtype=np.float64)
            return

        order = np.argsort(-gamma_seq)  # Descending channel quality
        r_max_sorted = w_hz * np.log2(1.0 + p_max * gamma_seq[order])
        cum_cap_bits = np.cumsum(r_max_sorted * dt)

        # If demand exceeds even 100% full-power pass capacity, transmit at P_max everywhere
        if cum_cap_bits[-1] <= total_demand_bits + 1e-6:
            self.x_plan = np.ones(T, dtype=np.int32)
            self.p_plan = np.full(T, p_max, dtype=np.float64)
            return

        best_energy_j = float("inf")
        best_x = np.zeros(T, dtype=np.int32)
        best_p = np.zeros(T, dtype=np.float64)

        for k in range(1, T + 1):
            if cum_cap_bits[k - 1] < total_demand_bits - 1e-6:
                continue

            idx_k = order[:k]
            g_k = gamma_seq[idx_k]

            # Bisection for KKT water-filling level nu: sum W * log2(1 + g_i * p_i) * dt == D
            inv_g = 1.0 / g_k
            nu_lo = float(np.min(inv_g))
            nu_hi = float(np.max(inv_g) + p_max)
            for _ in range(75):
                nu_mid = 0.5 * (nu_lo + nu_hi)
                p_mid = np.clip(nu_mid - inv_g, 0.0, p_max)
                bits_mid = float(np.sum(w_hz * np.log2(1.0 + g_k * p_mid) * dt))
                if bits_mid < total_demand_bits:
                    nu_lo = nu_mid
                else:
                    nu_hi = nu_mid

            p_k = np.clip(nu_hi - inv_g, 0.0, p_max)
            active_mask = p_k > 1e-9
            k_eff = int(np.sum(active_mask))
            if k_eff == 0:
                continue

            e_active = float(np.sum((p_k[active_mask] / eta_pa + p_act) * dt))
            e_sleep = (T - k_eff) * p_slp * dt
            e_total_comm = e_active + e_sleep

            if e_total_comm < best_energy_j:
                best_energy_j = e_total_comm
                cand_x = np.zeros(T, dtype=np.int32)
                cand_p = np.zeros(T, dtype=np.float64)
                cand_x[idx_k[active_mask]] = 1
                cand_p[idx_k[active_mask]] = p_k[active_mask]
                best_x = cand_x
                best_p = cand_p

        self.x_plan = best_x
        self.p_plan = best_p

    def select_action(self, obs: np.ndarray, info: Dict[str, Any]) -> Dict[str, float]:
        t = info["t"]
        return {
            "x": int(self.x_plan[t]),
            "p": float(self.p_plan[t]),
            "alpha": 0,
        }
