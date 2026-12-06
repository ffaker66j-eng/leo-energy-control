"""
用于第二阶段轻量深度强化学习训练（PPO / SAC）的外部Gymnasium封装器。

Strictly preserves `envs/env.py` untouched (`git diff envs/env.py` == empty).
Implements the literature-grounded MDP & Reward Shaping design:
  1) 1D Dead-Zone Continuous Action Mapping (adapted from Ran TVT 2024 [R1] & Ou TVT 2026 [R3]):
     Merges binary switch x(t) in {0, 1} and continuous RF power p(t) in [0, P_max]
     into a single monotonic scalar action a in [-1, 1], eliminating zero-gradient dead
     regions when x(t) = 0.
  2) Unaliased 11-Dim Causal Observation Vector:
     Resolves initial-slot load aliasing under multi-load domain randomization without
     leaking any non-causal future channel realizations.
  3) Potential-Preserving Dense Progress + Battery DoD + Terminal SLA Reward Shaping
     (adapted from Ran TVT 2024 [R1] & Zhong IoTJ 2026 [R4]).
  4) Anti-Overfitting Episode Domain Randomization:
     Randomizes pass traffic load rho in [20%, 80%], sunlight/eclipse mode, and initial
     battery energy E_bat(1) on every training episode reset.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from configs.default_config import EnvConfig
from envs.env import BITS_PER_GB, LeoDownlinkEnv

DEAD_ZONE_THRESHOLD: float = -0.20
P_MIN_EFF_W: float = 3.5  # Strictly below Oracle's global minimum active power (~4.21 W at zenith)
OBS_DIM_DRL: int = 11


def decode_deadzone_action(
    raw_scalar: float,
    p_max_w: float,
    q_bits: float = 1.0,
    dead_zone: float = DEAD_ZONE_THRESHOLD,
    p_min_eff_w: float = P_MIN_EFF_W,
) -> Tuple[int, float]:
    """
    Map 1D continuous action a in [-1, 1] -> physical (x in {0, 1}, p in [0, P_max]).

      q_bits <= 1e-3 or a <= dead_zone  =>  x = 0, p = 0.0 W (Sleep)
      a > dead_zone                     =>  x = 1, p in [p_min_eff_w, p_max_w]

    Eliminates the non-convex J/bit -> inf chasm for p in (0, 3.5 W) caused by static
    activation power P_act = 8 W while strictly preserving the entire KKT-optimal power
    range (p*_EE >= 4.21 W at zenith across all loads).
    """
    if q_bits <= 1e-3:
        return 0, 0.0
    a = float(np.clip(raw_scalar, -1.0, 1.0))
    if a <= dead_zone:
        return 0, 0.0
    frac = (a - dead_zone) / (1.0 - dead_zone)
    p_w = p_min_eff_w + frac * (p_max_w - p_min_eff_w)
    return 1, float(np.clip(p_w, p_min_eff_w, p_max_w))


def compute_rem_det_cap_bits(spec: Dict[str, Any]) -> np.ndarray:
    """Precompute static orbital remaining max capacity after slot t: sum_{k=t+1}^{T-1} R_max(k)*dt."""
    r_max_seq = spec["r_max_det_seq"]
    dt = spec["dt_sec"]
    rev_cum = np.cumsum((r_max_seq * dt)[::-1])[::-1]
    return np.append(rev_cum[1:], 0.0)


def build_drl_obs(
    raw_obs: np.ndarray,
    info: Dict[str, Any],
    cfg: EnvConfig,
    max_cap_bits: float,
    rem_det_cap_bits: np.ndarray,
) -> np.ndarray:
    """
    Construct the 11-dimensional strictly causal normalized observation vector.

    Shared identically between `LeoDRLWrapper` (training) and `SB3DRLPolicy` (evaluation).
    """
    T = info["T"]
    idx = min(int(info["t"]), T - 1)
    t_norm = float(raw_obs[0])
    signed_phase = 2.0 * t_norm - 1.0  # < 0 rising toward zenith, > 0 receding
    elev_norm = float(raw_obs[1])
    snr_max_norm = float(raw_obs[3])

    q_bits = float(info["q_bits"])
    d_req_bits = float(info["d_req_bits"])
    q_frac_req = float(np.clip(q_bits / max(d_req_bits, 1.0), 0.0, 2.0))
    q_frac_cap = float(np.clip(q_bits / max(max_cap_bits, 1.0), 0.0, 1.5))
    load_ratio = float(np.clip(d_req_bits / max(max_cap_bits, 1.0), 0.0, 1.5))

    rem_cap_after = float(rem_det_cap_bits[idx]) if idx < len(rem_det_cap_bits) else 0.0
    urgency_ratio = float(np.clip(q_bits / max(rem_cap_after, 0.02 * max_cap_bits), 0.0, 2.5))

    bat_span = max(cfg.e_bat_max_j - cfg.e_bat_min_j, 1.0)
    bat_norm = float(np.clip((info["e_bat_j"] - cfg.e_bat_min_j) / bat_span, -1.5, 1.5))

    rem_slots = int(info["remaining_slots"])
    net_fixed_j = rem_slots * (cfg.p_base_w + cfg.p_slp_w - info["p_solar_w"]) * info["dt_sec"]
    comm_margin_j = (info["e_bat_j"] - cfg.e_bat_min_j) - max(0.0, net_fixed_j)
    net_bat_margin = float(np.clip(comm_margin_j / 12000.0, -1.5, 2.0))

    solar_norm = float(raw_obs[6])

    return np.array(
        [
            t_norm,
            signed_phase,
            elev_norm,
            snr_max_norm,
            q_frac_req,
            q_frac_cap,
            load_ratio,
            urgency_ratio,
            bat_norm,
            net_bat_margin,
            solar_norm,
        ],
        dtype=np.float32,
    )


class LeoDRLWrapper(gym.Env):
    """
    Standalone Gymnasium training/evaluation wrapper around the frozen `LeoDownlinkEnv`.

    Does NOT modify `envs/env.py` in any way.
    """

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        base_config: Optional[EnvConfig] = None,
        *,
        randomize_domain: bool = True,
        load_range: Tuple[float, float] = (0.20, 0.80),
        eclipse_prob: float = 0.35,
        init_bat_sun_kj_range: Tuple[float, float] = (43.0, 55.0),
        init_bat_ecl_kj_range: Tuple[float, float] = (46.5, 54.0),
        dead_zone: float = DEAD_ZONE_THRESHOLD,
        p_min_eff_w: float = P_MIN_EFF_W,
        shaping_gamma: float = 1.0,
        w_progress_per_gb: float = 4.5,
        w_energy_per_kj: float = 1.0,
        w_bat_viol_per_kj: float = 6.0,
        w_sla_miss_per_gb: float = 40.0,
    ):
        super().__init__()
        cfg = (base_config if base_config is not None else EnvConfig()).with_updates(
            normalize_action=False
        )
        self.base_env = LeoDownlinkEnv(cfg)
        self._spec = self.base_env.get_static_pass_spec()
        self._rem_det_cap_bits = compute_rem_det_cap_bits(self._spec)

        self.randomize_domain = randomize_domain
        self.load_range = load_range
        self.eclipse_prob = eclipse_prob
        self.init_bat_sun_kj_range = init_bat_sun_kj_range
        self.init_bat_ecl_kj_range = init_bat_ecl_kj_range
        self.dead_zone = dead_zone
        self.p_min_eff_w = p_min_eff_w
        self.shaping_gamma = float(shaping_gamma)

        # Reward shaping hyperparameters
        self.w_progress_per_gb = w_progress_per_gb
        self.w_energy_per_kj = w_energy_per_kj
        self.w_bat_viol_per_kj = w_bat_viol_per_kj
        self.w_sla_miss_per_gb = w_sla_miss_per_gb

        self._rng = np.random.default_rng()

        obs_low = np.array(
            [0.0, -1.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, -1.5, -1.5, 0.0], dtype=np.float32
        )
        obs_high = np.array(
            [1.0, 1.0, 1.0, 2.0, 2.0, 1.5, 1.5, 2.5, 1.5, 2.0, 1.0], dtype=np.float32
        )
        self.observation_space = spaces.Box(low=obs_low, high=obs_high, dtype=np.float32)
        self.action_space = spaces.Box(
            low=np.array([-1.0], dtype=np.float32),
            high=np.array([1.0], dtype=np.float32),
            dtype=np.float32,
        )

    def _sample_training_options(self) -> Dict[str, Any]:
        """Sample diverse (load_ratio, eclipse, e_bat_init_j) while preserving physical feasibility."""
        is_eclipse = bool(self._rng.random() < self.eclipse_prob)
        rho = float(self._rng.uniform(self.load_range[0], self.load_range[1]))

        if not is_eclipse:
            e_init_kj = float(
                self._rng.uniform(self.init_bat_sun_kj_range[0], self.init_bat_sun_kj_range[1])
            )
        else:
            # Ensure initial battery in eclipse makes joint (100% SLA + E_bat >= 36 kJ) feasible,
            # while explicitly covering tight regimes like (rho=0.50, E_init=47 kJ)!
            approx_min_total_kj = 1.93 + 23.2 * (rho ** 1.52)
            feasible_floor_kj = max(self.init_bat_ecl_kj_range[0], 36.0 + approx_min_total_kj + 0.35)
            high_kj = max(feasible_floor_kj + 2.0, self.init_bat_ecl_kj_range[1])
            e_init_kj = float(self._rng.uniform(feasible_floor_kj, high_kj))

        return {
            "load_ratio": rho,
            "eclipse": is_eclipse,
            "e_bat_init_j": e_init_kj * 1.0e3,
        }

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        if options is not None:
            merged_opts = dict(options)
        elif self.randomize_domain:
            merged_opts = self._sample_training_options()
        else:
            merged_opts = {}

        raw_obs, info = self.base_env.reset(seed=seed, options=merged_opts)
        drl_obs = build_drl_obs(
            raw_obs,
            info,
            self.base_env.cfg,
            self.base_env.max_pass_capacity_bits,
            self._rem_det_cap_bits,
        )
        return drl_obs, info

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        scalar_a = float(np.asarray(action, dtype=np.float64).reshape(-1)[0])
        q_before_bits = self.base_env.q_bits
        q_before_gb = q_before_bits / BITS_PER_GB
        prev_shortfall_j = max(0.0, self.base_env.cfg.e_bat_min_j - self.base_env.e_bat_j)

        x_cmd, p_cmd = decode_deadzone_action(
            scalar_a,
            self.base_env.cfg.p_max_w,
            q_bits=q_before_bits,
            dead_zone=self.dead_zone,
            p_min_eff_w=self.p_min_eff_w,
        )
        raw_obs, _raw_rew, terminated, truncated, info = self.base_env.step(
            {"x": x_cmd, "p": p_cmd, "alpha": 0}
        )

        # 1) True communication + control energy cost (in kJ)
        e_step_kj = (info["e_comm_j"] + info["e_ctrl_j"]) / 1.0e3
        r_energy = -self.w_energy_per_kj * e_step_kj

        # 2) Exact Ng-Harada-Russell (ICML 1999) policy-invariant PBRS:
        #    Phi(s) = -w_prog * Q_gb(s)
        #    F(s_t, s_{t+1}) = gamma * Phi(s_{t+1}) - Phi(s_t)
        #                    = w_prog * (Q_gb(t) - gamma * Q_gb(t+1))
        #    Discounted sum over any 100%-SLA trajectory equals exact constant w_prog * D_req_gb
        #    for ANY gamma in (0, 1], eliminating early-transmission impatience bias!
        q_after_gb = float(info["q_gb"])
        r_progress = self.w_progress_per_gb * (q_before_gb - self.shaping_gamma * q_after_gb)

        # 3) Tiny penalty if agent leaves switch x=1 when queue was already completely empty
        r_idle_waste = 0.0
        if q_before_bits <= 1e-3 and x_cmd == 1:
            r_idle_waste = -0.04 * (1.0 + p_cmd / max(self.base_env.cfg.p_max_w, 1.0))

        # 4) Battery DoD safety penalty on incremental shortfall below E_bat^min (Zhong IoTJ 2026)
        cur_shortfall_j = info["bat_shortfall_j"]
        inc_shortfall_kj = max(0.0, cur_shortfall_j - prev_shortfall_j) / 1.0e3
        level_shortfall_kj = cur_shortfall_j / 1.0e3
        r_battery = -self.w_bat_viol_per_kj * (inc_shortfall_kj + 0.15 * level_shortfall_kj)

        # 5) Smooth terminal SLA incomplete penalty at t = T (sqrt term gives infinite
        #    marginal gradient as rem_gb -> 0+, driving exact 100.00% queue completion)
        r_sla = 0.0
        if terminated and info["q_bits"] > 1e-3:
            rem_gb = max(0.0, info["q_gb"])
            rem_frac = info["q_bits"] / max(info["d_req_bits"], 1.0)
            r_sla = -(
                self.w_sla_miss_per_gb * rem_gb
                + 14.0 * (rem_gb ** 0.5)
                + 10.0 * rem_frac
            )

        shaped_reward = float(r_energy + r_progress + r_idle_waste + r_battery + r_sla)

        drl_obs = build_drl_obs(
            raw_obs,
            info,
            self.base_env.cfg,
            self.base_env.max_pass_capacity_bits,
            self._rem_det_cap_bits,
        )
        return drl_obs, shaped_reward, terminated, truncated, info
