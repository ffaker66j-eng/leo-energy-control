"""
Family 1: Engineering Heuristic Baselines (`Greedy` and `ElevBest`).

1) `GreedyPolicy` ("Greedy"):
   Transmits immediately at full RF power P_max from the start of the pass until
   the onboard data queue Q(t) is empty, then enters sleep mode.

2) `ElevThresholdPolicy` ("ElevBest"):
   Exploits LEO pass geometry by gating transmission to a symmetric high-elevation
   window theta(t) >= theta_th around zenith at constant power P_max, sleeping
   at low-elevation pass edges to save both path-loss energy and static activation power.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np

from baselines.base import BasePolicy
from envs.env import LeoDownlinkEnv


class GreedyPolicy(BasePolicy):
    """Immediate full-power transmission until data buffer empties."""

    def __init__(self, name: str = "Greedy"):
        self.name = name
        self.p_max_w: float = 20.0

    def reset(self, obs: np.ndarray, info: Dict[str, Any], env: LeoDownlinkEnv) -> None:
        self.p_max_w = env.cfg.p_max_w

    def select_action(self, obs: np.ndarray, info: Dict[str, Any]) -> Dict[str, float]:
        if info["q_bits"] > 1e-3:
            return {"x": 1, "p": self.p_max_w, "alpha": 0}
        return {"x": 0, "p": 0.0, "alpha": 0}


class ElevThresholdPolicy(BasePolicy):
    """
    Elevation-threshold constant-power policy (`ElevBest`).

    If `theta_th_deg` is None (default `ElevBest` benchmark in `基础模型_精简定稿.md`),
    automatically selects the highest symmetric elevation threshold whose deterministic
    window capacity at P_max covers D_req. Includes a causal end-of-pass fallback if
    unexpected channel fading leaves residual data near pass termination.
    """

    def __init__(self, theta_th_deg: Optional[float] = None, name: str = "ElevBest"):
        self.name = name
        self.fixed_theta_th_deg = theta_th_deg
        self.active_theta_th_deg: float = 15.0
        self.p_max_w: float = 20.0
        self._rem_det_cap_bits: np.ndarray = np.zeros(1, dtype=np.float64)

    def reset(self, obs: np.ndarray, info: Dict[str, Any], env: LeoDownlinkEnv) -> None:
        self.p_max_w = env.cfg.p_max_w
        spec = env.get_static_pass_spec()
        elev_seq = spec["elev_deg_seq"]
        r_max_seq = spec["r_max_det_seq"]
        dt = spec["dt_sec"]
        d_req_bits = info["d_req_bits"]

        # Static deterministic remaining capacity after slot t: sum_{k=t+1}^{T-1} R_max_det(k)*dt
        rev_cum = np.cumsum((r_max_seq * dt)[::-1])[::-1]
        self._rem_det_cap_bits = np.append(rev_cum[1:], 0.0)

        if self.fixed_theta_th_deg is not None:
            self.active_theta_th_deg = float(self.fixed_theta_th_deg)
            return

        # Sort unique symmetric elevation levels from zenith downward until window capacity >= D_req
        unique_thetas = np.sort(np.unique(np.round(elev_seq, 6)))[::-1]
        chosen_th = float(np.min(elev_seq))
        for th in unique_thetas:
            mask = elev_seq >= th - 1e-7
            cap_win = float(np.sum(r_max_seq[mask] * dt))
            if cap_win >= d_req_bits - 1e-6:
                chosen_th = float(th)
                break
        self.active_theta_th_deg = chosen_th

    def select_action(self, obs: np.ndarray, info: Dict[str, Any]) -> Dict[str, float]:
        q_bits = info["q_bits"]
        if q_bits <= 1e-3:
            return {"x": 0, "p": 0.0, "alpha": 0}

        t = info["t"]
        in_window = info["elev_deg"] >= self.active_theta_th_deg - 1e-6
        # Causal tail fallback only after passing zenith if fading left excess backlog
        urgent_tail = (t > len(self._rem_det_cap_bits) // 2) and (
            q_bits > self._rem_det_cap_bits[t] * 0.98
        )

        if in_window or urgent_tail:
            return {"x": 1, "p": self.p_max_w, "alpha": 0}
        return {"x": 0, "p": 0.0, "alpha": 0}
