"""
Family 3: Classical Online Control (`Lyapunov` Drift-Plus-Penalty).

Implements a strictly causal, zero-training online controller grounded in Lyapunov
Drift-Plus-Penalty (DPP) theory with a theta-shifted virtual pace-deficit queue and
a battery safety virtual queue (cf. Neely 2010; Gao IEEE TMC 2023; Ouyang IEEE TMC 2024).

Key Properties:
  1) Strictly Causal: Uses ONLY slot-t local state (current channel SNR gamma(t),
     current queue Q(t), current battery E_bat(t), remaining slot count T - t) and
     static link-budget bounds. Requires NO future channel/rain-fade lookahead.
  2) Closed-Form Per-Slot Solution: Minimizes the single-slot DPP upper bound
         Phi(x, p) = Lambda_E(t) * E_comm(x, p) - Lambda_Q(t) * R(x, p) * dt_tx
     analytically via water-filling for p*(t) and a discrete activation threshold
     for x*(t) in {0, 1}, O(1) arithmetic per slot (< 0.01 ms).
  3) Joint SLA & Battery Awareness: Automatically sleeps at low elevation, modulates
     continuous power smoothly near zenith, moderates draw when battery margin approaches
     E_bat^min in eclipse, and enforces finite-horizon pass completion Q(T+1) = 0.
"""

from __future__ import annotations

import math
from typing import Any, Dict

import numpy as np

from baselines.base import BasePolicy
from envs.env import LeoDownlinkEnv


class LyapunovDPPPolicy(BasePolicy):
    """Causal Shifted-Queue Drift-Plus-Penalty (DPP) online controller."""

    def __init__(
        self,
        v_weight: float = 12.0,
        bat_weight: float = 0.45,
        name: str = "Lyapunov",
    ):
        self.name = name
        self.v_weight = float(v_weight)
        self.bat_weight = float(bat_weight)

        # Static hardware & link-budget constants populated on reset
        self._w_hz: float = 100.0e6
        self._p_max_w: float = 20.0
        self._eta_pa: float = 0.35
        self._p_act_w: float = 8.0
        self._p_slp_w: float = 1.0
        self._p_base_w: float = 5.0
        self._rem_det_cap_bits: np.ndarray = np.zeros(1, dtype=np.float64)

        # Online virtual queue state Z(t) (in Gbit)
        self.z_pace_gbit: float = 0.0

    def reset(self, obs: np.ndarray, info: Dict[str, Any], env: LeoDownlinkEnv) -> None:
        cfg = env.cfg
        self._w_hz = cfg.bandwidth_hz
        self._p_max_w = cfg.p_max_w
        self._eta_pa = cfg.pa_efficiency
        self._p_act_w = cfg.p_act_w
        self._p_slp_w = cfg.p_slp_w
        self._p_base_w = cfg.p_base_w

        # Static geometric bounds only (orbital ephemeris link budget, zero zeta lookahead)
        spec = env.get_static_pass_spec()
        gamma_det = spec["gamma_det_seq"]
        gamma_min = float(np.min(gamma_det))
        gamma_max = float(np.max(gamma_det))
        r_max_det = spec["r_max_det_seq"]
        dt = spec["dt_sec"]
        rev_cum = np.cumsum((r_max_det * dt)[::-1])[::-1]
        self._rem_det_cap_bits = np.append(rev_cum[1:], 0.0)

        # Theta-shift initialization Z(0) of the virtual pace queue (prevents cold-start lag
        # during the rising half of a finite-duration LEO pass)
        d_req_bits = info["d_req_bits"]
        cap_bits = spec["max_pass_capacity_bits"]
        load_est = d_req_bits / max(cap_bits, 1.0)

        est_duty = min(0.95, max(0.42, 1.32 * load_est))
        r_target_on = d_req_bits / max(est_duty * spec["T"] * spec["dt_sec"], 1e-6)
        gamma_ref = math.sqrt(gamma_min * gamma_max) * 1.25  # Nominal active-window SNR scale
        wf_init = max(
            (self._p_act_w - self._p_slp_w) * self._eta_pa * 1.4,
            (2.0 ** (r_target_on / self._w_hz)) / gamma_ref,
        )
        w_ghz = self._w_hz / 1.0e9
        self.z_pace_gbit = self.v_weight * wf_init * math.log(2.0) / (w_ghz * self._eta_pa)

    def select_action(self, obs: np.ndarray, info: Dict[str, Any]) -> Dict[str, float]:
        q_bits = info["q_bits"]
        rem_slots = info["remaining_slots"]
        dt = info["dt_sec"]

        if q_bits <= 1e-3 or rem_slots <= 0:
            return {"x": 0, "p": 0.0, "alpha": 0}

        gamma_t = info["gamma"]
        w_ghz = self._w_hz / 1.0e9

        # 1) Battery safety virtual queue Z_bat(t): penalizes high power if net margin above E_min is tight
        net_fixed_drain_j = rem_slots * (self._p_base_w + self._p_slp_w - info["p_solar_w"]) * dt
        usable_comm_margin_j = (info["e_bat_j"] - info["e_bat_min_j"]) - max(0.0, net_fixed_drain_j)
        z_bat = max(0.0, min(1.5, (2800.0 - usable_comm_margin_j) / 2800.0))

        lambda_e = self.v_weight * (1.0 + self.bat_weight * z_bat)
        lambda_q = self.z_pace_gbit

        # 2) Exact closed-form DPP single-slot water-filling power p*(t)
        wf_level = (lambda_q * w_ghz * self._eta_pa) / (lambda_e * math.log(2.0))
        p_star = min(self._p_max_w, max(0.0, wf_level - 1.0 / max(gamma_t, 1e-12)))

        # Cap p_star so we never allocate excess power beyond emptying current buffer Q(t)
        r_max_cur = self._w_hz * math.log2(1.0 + self._p_max_w * gamma_t)
        if q_bits < r_max_cur * dt:
            p_buf_cap = (2.0 ** (q_bits / (self._w_hz * dt)) - 1.0) / max(gamma_t, 1e-12)
            p_star = min(p_star, max(0.0, p_buf_cap))

        # 3) Discrete active vs. sleep DPP comparison: Phi(1, p*) vs Phi(0, 0)
        rate_star_bps = self._w_hz * math.log2(1.0 + gamma_t * p_star)
        phi_active = lambda_e * (p_star / self._eta_pa + self._p_act_w) - lambda_q * (rate_star_bps / 1.0e9)
        phi_sleep = lambda_e * self._p_slp_w

        # 4) Causal finite-horizon deadline guard: ensures Q(T+1) = 0 at pass end
        t_idx = info["t"]
        rem_safe_cap_bits = self._rem_det_cap_bits[t_idx] * 0.94
        if q_bits > rem_safe_cap_bits:
            req_rate_bps = (q_bits - rem_safe_cap_bits) / dt
            p_floor = min(self._p_max_w, max(0.0, (2.0 ** (req_rate_bps / self._w_hz) - 1.0) / max(gamma_t, 1e-12)))
            p_cmd = max(p_star, p_floor)
            x_cmd = 1
        elif p_star > 1e-6 and phi_active < phi_sleep:
            x_cmd = 1
            p_cmd = p_star
        else:
            x_cmd = 0
            p_cmd = 0.0

        # 5) Causal virtual pace-queue update Z(t+1) = max(0, Z(t) + a_virt(t) - sent_est(t))
        pace_target_gbit = (q_bits / rem_slots) / 1.0e9
        sent_est_bits = min(q_bits, (x_cmd * self._w_hz * math.log2(1.0 + gamma_t * p_cmd)) * dt)
        self.z_pace_gbit = max(0.0, self.z_pace_gbit + pace_target_gbit - sent_est_bits / 1.0e9)

        return {"x": x_cmd, "p": float(p_cmd), "alpha": 0}
