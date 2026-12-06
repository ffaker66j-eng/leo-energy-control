"""
适用于低轨卫星地面下行链路能量控制的Gymnasium风格仿真环境

Implements the exact "4 Hard Bones + 7 Core Formulas" model specified in
`基础模型_精简定稿.md`:
  - Formula 1: Time-varying slant-range FSPL channel gain h(t) with fading slot zeta(t)
  - Formula 2: Shannon downlink data rate R(t)
  - Formula 3: Dynamic PA + active/sleep static communication energy E_comm(t)
  - Formula 4: Total onboard energy E_total(t) with reserved LLM/lightweight slot E_ctrl(t)
  - Formula 5: Solar energy harvesting & battery state evolution E_bat(t+1)
  - Formula 6: Onboard data buffer evolution Q(t+1) and pass SLA delivery
  - Formula 7: Joint switch, power, and model-selection energy minimization objective
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np

from configs.default_config import EnvConfig

try:
    import gymnasium as gym
    from gymnasium import spaces

    _GYM_BASE = gym.Env
    _HAS_GYMNASIUM = True
except ImportError:
    _HAS_GYMNASIUM = False

    class _BaseEnv:
        """Minimal Gymnasium-compatible Env base class when gymnasium is not installed."""

        metadata: Dict[str, Any] = {"render_modes": []}

        def reset(self, *, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None):
            raise NotImplementedError

        def step(self, action: Any):
            raise NotImplementedError

        def close(self) -> None:
            pass

    class _BoxSpace:
        """Lightweight Gymnasium-compatible Box space."""

        def __init__(self, low: np.ndarray, high: np.ndarray, dtype=np.float32):
            self.low = np.asarray(low, dtype=dtype)
            self.high = np.asarray(high, dtype=dtype)
            self.shape = self.low.shape
            self.dtype = dtype

        def sample(self, rng: Optional[np.random.Generator] = None) -> np.ndarray:
            gen = rng if rng is not None else np.random.default_rng()
            return gen.uniform(self.low, self.high).astype(self.dtype)

        def contains(self, x: Any) -> bool:
            arr = np.asarray(x, dtype=self.dtype)
            return arr.shape == self.shape and bool(
                np.all(arr >= self.low - 1e-6) and np.all(arr <= self.high + 1e-6)
            )

    class _SpacesNamespace:
        Box = _BoxSpace

    _GYM_BASE = _BaseEnv
    spaces = _SpacesNamespace()


BITS_PER_GB: float = 8.0e9  # Standard decimal gigabyte in communication link budgets (1 GB = 8 Gbit)


class LeoDownlinkEnv(_GYM_BASE):
    """
    Standard Gymnasium-interface environment for single-pass LEO downlink energy control.

    Observation vector `obs` (shape=(8,), float32):
      [0] t_norm        : Normalized slot index t / (T - 1) in [0, 1]
      [1] elev_norm     : Normalized elevation (theta(t) - theta_min) / (theta_max - theta_min) in [0, 1]
      [2] d_norm        : Normalized slant range d(t) / d_max in [0, 1]
      [3] snr_max_norm  : Normalized full-power SNR in dB (scaled by 15 dB)
      [4] q_norm        : Remaining queue ratio Q(t) / max(D_req, 1)
      [5] bat_norm      : Usable battery margin ratio (E_bat(t) - E_min) / (E_max - E_min)
      [6] solar_norm    : Normalized solar input P_solar(t) / max(P_solar_sun, 1)
      [7] zeta_cur      : Current channel perturbation factor zeta(t) in (0, 1]

    Action formats accepted by `step(action)`:
      1) Dict: `{"x": 0 or 1, "p": float in [0, P_max], "alpha": 0 or 1 (optional)}`
      2) Array/Tuple of length 2 or 3:
         - Default (`cfg.normalize_action == False`): `[x, p]` or `[x, p, alpha]` in physical units
         - Normalized RL mode (`cfg.normalize_action == True`): values in `[-1, 1]` mapped linearly
    """

    metadata = {"render_modes": ["human"]}

    def __init__(self, config: Optional[EnvConfig] = None):
        super().__init__()
        self.cfg: EnvConfig = config if config is not None else EnvConfig()
        self._rng: np.random.Generator = np.random.default_rng()

        # Precompute deterministic circular-orbit pass geometry & link budget
        self._build_orbit_and_link_profile()

        # Define Gymnasium observation & action spaces
        obs_low = np.array([0.0, 0.0, 0.0, -1.0, 0.0, -2.0, 0.0, 0.0], dtype=np.float32)
        obs_high = np.array([1.0, 1.0, 1.0, 2.0, 5.0, 1.5, 1.0, 1.5], dtype=np.float32)
        self.observation_space = spaces.Box(low=obs_low, high=obs_high, dtype=np.float32)

        act_dim = 3 if self.cfg.enable_ctrl_cost else 2
        if self.cfg.normalize_action:
            self.action_space = spaces.Box(
                low=-np.ones(act_dim, dtype=np.float32),
                high=np.ones(act_dim, dtype=np.float32),
                dtype=np.float32,
            )
        else:
            high_vec = [1.0, self.cfg.p_max_w] + ([1.0] if act_dim == 3 else [])
            self.action_space = spaces.Box(
                low=np.zeros(act_dim, dtype=np.float32),
                high=np.array(high_vec, dtype=np.float32),
                dtype=np.float32,
            )

        # Episode dynamic state variables (initialized in reset)
        self.t: int = 0
        self.q_bits: float = 0.0
        self.d_req_bits: float = 0.0
        self.e_bat_j: float = self.cfg.e_bat_init_j
        self.zeta_seq: np.ndarray = np.ones(self.T, dtype=np.float64)
        self.h_seq: np.ndarray = self.h_det_seq.copy()
        self.arrival_bits_seq: np.ndarray = np.zeros(self.T, dtype=np.float64)

        # Episode cumulative trackers
        self.cum_e_comm_j: float = 0.0
        self.cum_e_ctrl_j: float = 0.0
        self.cum_e_total_j: float = 0.0
        self.min_e_bat_j: float = self.cfg.e_bat_init_j
        self.battery_violated: bool = False

    def _build_orbit_and_link_profile(self) -> None:
        """Compute slant range d(t), elevation theta(t), and deterministic FSPL gain h_det(t)."""
        re_km = self.cfg.earth_radius_km
        h_km = self.cfg.orbit_altitude_km
        mu = self.cfg.grav_param_km3_s2
        th_min = self.cfg.theta_min_rad
        th_max = self.cfg.theta_max_rad
        dt = self.cfg.dt_sec

        # Standard 6-line analytical LEO pass geometry (`基础模型_精简定稿.md` Appendix)
        self.omega_rad_s: float = 1.0 / math.sqrt(((re_km + h_km) ** 3) / mu)
        self.psi0_rad: float = math.acos(re_km / (re_km + h_km) * math.cos(th_max)) - th_max
        self.psi_m_rad: float = math.acos(re_km / (re_km + h_km) * math.cos(th_min)) - th_min
        self.t_half_sec: float = math.acos(math.cos(self.psi_m_rad) / math.cos(self.psi0_rad)) / self.omega_rad_s

        self.T: int = int((2.0 * self.t_half_sec) // dt) + 1  # T = 77 slots (385 s)
        self.u_sec: np.ndarray = np.linspace(-self.t_half_sec, self.t_half_sec, self.T)

        cos_psi = math.cos(self.psi0_rad) * np.cos(self.omega_rad_s * self.u_sec)
        self.d_km_seq: np.ndarray = np.sqrt(
            re_km ** 2 + (re_km + h_km) ** 2 - 2.0 * re_km * (re_km + h_km) * cos_psi
        )
        sin_elev = np.clip(((re_km + h_km) * cos_psi - re_km) / self.d_km_seq, -1.0, 1.0)
        self.elev_deg_seq: np.ndarray = np.degrees(np.arcsin(sin_elev))

        # Formula 1 (deterministic part): FSPL channel power gain
        d_m = self.d_km_seq * 1.0e3
        fspl = (4.0 * math.pi * self.cfg.carrier_freq_hz * d_m / self.cfg.speed_of_light_m_s) ** 2
        self.h_det_seq: np.ndarray = (self.cfg.tx_gain_linear * self.cfg.rx_gain_linear) / fspl

        # Normalized deterministic channel-to-noise ratio per Watt: gamma_det(t) = h_det(t) / (N0 * W)
        self.gamma_det_seq: np.ndarray = self.h_det_seq / self.cfg.noise_power_w
        self.snr_max_det_db_seq: np.ndarray = 10.0 * np.log10(self.cfg.p_max_w * self.gamma_det_seq)

        # Full-power pass capacity C_max (bits and GB)
        self.r_max_det_seq: np.ndarray = self.cfg.bandwidth_hz * np.log2(
            1.0 + self.cfg.p_max_w * self.gamma_det_seq
        )
        self.max_pass_capacity_bits: float = float(np.sum(self.r_max_det_seq * dt))
        self.max_pass_capacity_gb: float = self.max_pass_capacity_bits / BITS_PER_GB

    def _sample_channel_perturbation(self) -> np.ndarray:
        """Generate per-slot atmospheric/rain attenuation factor zeta(t) in (0, 1]."""
        if not self.cfg.stochastic_channel:
            return np.ones(self.T, dtype=np.float64)

        # Correlated first-order Gauss-Markov log-attenuation (weather/cloud/rain fade in Ka-band)
        sigma = self.cfg.fading_severity
        rho_corr = 0.85
        z_raw = np.zeros(self.T, dtype=np.float64)
        z_raw[0] = self._rng.normal(0.0, sigma)
        for k in range(1, self.T):
            z_raw[k] = rho_corr * z_raw[k - 1] + math.sqrt(1.0 - rho_corr ** 2) * self._rng.normal(0.0, sigma)

        # Elevation-dependent attenuation amplification (lower elevation -> longer atmospheric path)
        sin_el = np.sin(np.radians(np.maximum(self.elev_deg_seq, 10.0)))
        path_factor = np.sin(self.cfg.theta_max_rad) / sin_el
        atten_db = np.maximum(0.0, (0.8 * sigma + np.abs(z_raw)) * 6.0 * path_factor)
        zeta = 10.0 ** (-atten_db / 10.0)
        return np.clip(zeta, 0.08, 1.0)

    def _sample_arrivals(self) -> np.ndarray:
        """Generate per-slot dynamic packet arrivals A(t) in bits (0 in default pass mode)."""
        if self.cfg.dynamic_arrival_rate_bps <= 0.0:
            return np.zeros(self.T, dtype=np.float64)
        mean_bits = self.cfg.dynamic_arrival_rate_bps * self.cfg.dt_sec
        return self._rng.poisson(lam=mean_bits / 1e6, size=self.T).astype(np.float64) * 1e6

    def _decode_action(self, action: Union[Dict[str, Any], np.ndarray, list, tuple]) -> Tuple[int, float, int]:
        """Convert external action into physical (x_t in {0,1}, p_t in [0, x_t*P_max], alpha_t in {0,1})."""
        if isinstance(action, dict):
            x_raw = float(action.get("x", 0))
            p_raw = float(action.get("p", 0.0))
            alpha_raw = float(action.get("alpha", 0))
            x_t = 1 if x_raw >= 0.5 else 0
            p_t = float(np.clip(p_raw, 0.0, self.cfg.p_max_w)) if x_t == 1 else 0.0
            alpha_t = (1 if alpha_raw >= 0.5 else 0) if self.cfg.enable_ctrl_cost else 0
            return x_t, p_t, alpha_t

        arr = np.asarray(action, dtype=np.float64).reshape(-1)
        if arr.size < 2:
            raise ValueError(f"Expected action of length >= 2, got shape {arr.shape}")

        if self.cfg.normalize_action:
            # Map [-1, 1] -> physical control variables
            x_t = 1 if arr[0] >= 0.0 else 0
            p_norm = 0.5 * (np.clip(arr[1], -1.0, 1.0) + 1.0)
            p_t = float(p_norm * self.cfg.p_max_w) if x_t == 1 else 0.0
            alpha_t = (1 if (arr.size >= 3 and arr[2] >= 0.0) else 0) if self.cfg.enable_ctrl_cost else 0
        else:
            x_t = 1 if arr[0] >= 0.5 else 0
            p_t = float(np.clip(arr[1], 0.0, self.cfg.p_max_w)) if x_t == 1 else 0.0
            alpha_t = (1 if (arr.size >= 3 and arr[2] >= 0.5) else 0) if self.cfg.enable_ctrl_cost else 0

        return x_t, p_t, alpha_t

    def _get_obs(self) -> np.ndarray:
        """Build normalized float32 observation vector at current slot `self.t`."""
        idx = min(self.t, self.T - 1)
        t_norm = idx / max(self.T - 1, 1)
        elev_span = max(self.cfg.theta_max_deg - self.cfg.theta_min_deg, 1e-6)
        elev_norm = (self.elev_deg_seq[idx] - self.cfg.theta_min_deg) / elev_span
        d_norm = self.d_km_seq[idx] / float(np.max(self.d_km_seq))

        gamma_cur = self.h_seq[idx] / self.cfg.noise_power_w
        snr_max_db = 10.0 * math.log10(max(self.cfg.p_max_w * gamma_cur, 1e-12))
        snr_max_norm = snr_max_db / 15.0

        q_norm = self.q_bits / max(self.d_req_bits, 1.0)
        bat_span = max(self.cfg.e_bat_max_j - self.cfg.e_bat_min_j, 1.0)
        bat_norm = (self.e_bat_j - self.cfg.e_bat_min_j) / bat_span
        solar_norm = self.cfg.p_solar_w / max(self.cfg.p_solar_sun_w, 1.0)
        zeta_cur = float(self.zeta_seq[idx]) if self.t < self.T else 1.0

        return np.array(
            [t_norm, elev_norm, d_norm, snr_max_norm, q_norm, bat_norm, solar_norm, zeta_cur],
            dtype=np.float32,
        )

    def _get_info(self) -> Dict[str, Any]:
        """Build causal physical state dictionary for current slot `self.t` (no future zeta leaked)."""
        done = self.t >= self.T
        idx = min(self.t, self.T - 1)
        h_cur = float(self.h_seq[idx])
        gamma_cur = h_cur / self.cfg.noise_power_w
        return {
            "t": self.t,
            "T": self.T,
            "remaining_slots": max(self.T - self.t, 0),
            "u_sec": float(self.u_sec[idx]) if not done else float(self.t_half_sec),
            "dt_sec": self.cfg.dt_sec,
            "d_km": float(self.d_km_seq[idx]),
            "elev_deg": float(self.elev_deg_seq[idx]),
            "zeta": float(self.zeta_seq[idx]),
            "h": h_cur,
            "gamma": gamma_cur,
            "snr_max_db": 10.0 * math.log10(max(self.cfg.p_max_w * gamma_cur, 1e-12)),
            "q_bits": self.q_bits,
            "q_gb": self.q_bits / BITS_PER_GB,
            "d_req_bits": self.d_req_bits,
            "d_req_gb": self.d_req_bits / BITS_PER_GB,
            "e_bat_j": self.e_bat_j,
            "e_bat_kj": self.e_bat_j / 1.0e3,
            "e_bat_min_j": self.cfg.e_bat_min_j,
            "e_bat_max_j": self.cfg.e_bat_max_j,
            "p_solar_w": self.cfg.p_solar_w,
            "eclipse": self.cfg.eclipse,
            "cum_e_comm_j": self.cum_e_comm_j,
            "cum_e_ctrl_j": self.cum_e_ctrl_j,
            "cum_e_total_j": self.cum_e_total_j,
            "min_e_bat_j": self.min_e_bat_j,
            "battery_violated": self.battery_violated,
        }

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Reset environment to slot t=0 of a LEO satellite pass."""
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        opts = options or {}
        load_ratio = float(opts.get("load_ratio", self.cfg.load_ratio))
        d_req_gb_override = opts.get("d_req_gb", self.cfg.d_req_gb_override)
        if "eclipse" in opts:
            self.cfg = self.cfg.with_updates(eclipse=bool(opts["eclipse"]))

        if d_req_gb_override is not None:
            self.d_req_bits = float(d_req_gb_override) * BITS_PER_GB
        else:
            self.d_req_bits = load_ratio * self.max_pass_capacity_bits

        self.t = 0
        self.q_bits = self.d_req_bits
        self.e_bat_j = float(opts.get("e_bat_init_j", self.cfg.e_bat_init_j))

        # Formula 1: Channel sequence h(t) = h_det(t) * zeta(t)
        if "zeta_seq" in opts and opts["zeta_seq"] is not None:
            self.zeta_seq = np.asarray(opts["zeta_seq"], dtype=np.float64).copy()
        else:
            self.zeta_seq = self._sample_channel_perturbation()
        self.h_seq = self.h_det_seq * self.zeta_seq
        self.arrival_bits_seq = self._sample_arrivals()

        # Reset cumulative metrics
        self.cum_e_comm_j = 0.0
        self.cum_e_ctrl_j = 0.0
        self.cum_e_total_j = 0.0
        self.min_e_bat_j = self.e_bat_j
        self.battery_violated = self.e_bat_j < self.cfg.e_bat_min_j - 1e-6

        return self._get_obs(), self._get_info()

    def step(
        self, action: Union[Dict[str, Any], np.ndarray, list, tuple]
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """Advance one time slot t -> t + 1 following Formulas 2–7."""
        if self.t >= self.T:
            raise RuntimeError("Episode has already terminated. Call reset() before step().")

        x_t, p_t, alpha_t = self._decode_action(action)
        dt = self.cfg.dt_sec

        # Decision overhead (Formula 3 & 4 reserved slot)
        if self.cfg.enable_ctrl_cost:
            tau_ctrl = alpha_t * self.cfg.tau_heavy_s + (1 - alpha_t) * self.cfg.tau_light_s
            e_ctrl = alpha_t * self.cfg.e_heavy_j + (1 - alpha_t) * self.cfg.e_light_j
        else:
            tau_ctrl = 0.0
            e_ctrl = 0.0
        dt_tx = max(0.0, dt - tau_ctrl)

        # Optional BMS hard cutoff protection if configured
        bms_forced_off = False
        if self.cfg.enforce_battery_cutoff and x_t == 1:
            e_comm_tentative = (p_t / self.cfg.pa_efficiency + self.cfg.p_act_w) * dt_tx
            e_next_tentative = (
                self.e_bat_j + self.cfg.p_solar_w * dt - (e_comm_tentative + self.cfg.p_base_w * dt + e_ctrl)
            )
            if e_next_tentative < self.cfg.e_bat_min_j - 1e-9:
                # Throttle power to max safe level or force sleep
                max_e_comm = (
                    self.e_bat_j - self.cfg.e_bat_min_j + self.cfg.p_solar_w * dt - self.cfg.p_base_w * dt - e_ctrl
                )
                max_p_dc = (max_e_comm / max(dt_tx, 1e-9)) - self.cfg.p_act_w
                if max_p_dc >= 0.0 and dt_tx > 0.0:
                    p_t = min(p_t, max_p_dc * self.cfg.pa_efficiency)
                else:
                    x_t, p_t = 0, 0.0
                    bms_forced_off = True

        # Formula 2: Physical-layer Shannon downlink rate R(t)
        h_t = float(self.h_seq[self.t])
        gamma_t = h_t / self.cfg.noise_power_w
        rate_bps = x_t * self.cfg.bandwidth_hz * math.log2(1.0 + p_t * gamma_t) if x_t == 1 else 0.0

        # Potential vs actual transmitted bits from buffer Q(t)
        potential_bits = rate_bps * dt_tx
        sent_bits = min(self.q_bits, potential_bits)

        # Formula 3: Single-slot communication energy E_comm(t)
        if self.cfg.auto_sleep_on_empty and x_t == 1 and potential_bits > 0.0 and self.q_bits < potential_bits:
            # Modem drains remaining buffer in tau_on <= dt_tx, then transitions to sleep
            tau_on = self.q_bits / rate_bps if rate_bps > 0.0 else 0.0
            tau_slp = max(0.0, dt_tx - tau_on)
            e_comm = (p_t / self.cfg.pa_efficiency + self.cfg.p_act_w) * tau_on + self.cfg.p_slp_w * tau_slp
        else:
            e_comm = (
                x_t * (p_t / self.cfg.pa_efficiency + self.cfg.p_act_w) + (1 - x_t) * self.cfg.p_slp_w
            ) * dt_tx

        # Formula 4: Total onboard energy consumption E_total(t)
        e_base = self.cfg.p_base_w * dt
        e_total = e_comm + e_base + e_ctrl

        # Formula 5: Solar harvesting & battery state evolution E_bat(t+1)
        e_solar = self.cfg.p_solar_w * dt
        e_bat_next = min(self.cfg.e_bat_max_j, self.e_bat_j + e_solar - e_total)
        bat_shortfall_j = max(0.0, self.cfg.e_bat_min_j - e_bat_next)
        if bat_shortfall_j > 1e-6:
            self.battery_violated = True

        # Formula 6: Data queue evolution Q(t+1)
        arrived_bits = float(self.arrival_bits_seq[self.t])
        q_next = max(0.0, self.q_bits - potential_bits) + arrived_bits

        # Advance slot index & update trackers
        self.e_bat_j = e_bat_next
        self.q_bits = q_next
        self.cum_e_comm_j += e_comm
        self.cum_e_ctrl_j += e_ctrl
        self.cum_e_total_j += e_total
        self.min_e_bat_j = min(self.min_e_bat_j, self.e_bat_j)
        self.t += 1

        terminated = self.t >= self.T
        truncated = False

        # Formula 7: Reward signal aligned with min sum(E_comm + E_ctrl) subject to battery & SLA
        reward = -(e_comm + e_ctrl) / self.cfg.reward_energy_scale_j
        if bat_shortfall_j > 0.0:
            reward -= self.cfg.penalty_battery_per_kj * (bat_shortfall_j / 1.0e3)
        if terminated and self.q_bits > 1e-3:
            reward -= self.cfg.penalty_sla_per_gb * (self.q_bits / BITS_PER_GB)

        info = self._get_info()
        info.update(
            {
                "x": x_t,
                "p_w": p_t,
                "alpha": alpha_t,
                "rate_mbps": rate_bps / 1.0e6,
                "sent_bits": sent_bits,
                "sent_gb": sent_bits / BITS_PER_GB,
                "arrived_bits": arrived_bits,
                "dt_tx_sec": dt_tx,
                "e_comm_j": e_comm,
                "e_ctrl_j": e_ctrl,
                "e_base_j": e_base,
                "e_solar_j": e_solar,
                "e_total_j": e_total,
                "bat_shortfall_j": bat_shortfall_j,
                "bms_forced_off": bms_forced_off,
                "sla_met": (self.q_bits <= 1e-3) if terminated else None,
            }
        )

        return self._get_obs(), float(reward), terminated, truncated, info

    def get_static_pass_spec(self) -> Dict[str, Any]:
        """
        Return static deterministic pass geometry & link-budget curves.

        Safe for causal/heuristic controllers that know orbital ephemeris in advance
        WITHOUT leaking stochastic realization `zeta_seq`.
        """
        return {
            "T": self.T,
            "dt_sec": self.cfg.dt_sec,
            "u_sec": self.u_sec.copy(),
            "d_km_seq": self.d_km_seq.copy(),
            "elev_deg_seq": self.elev_deg_seq.copy(),
            "h_det_seq": self.h_det_seq.copy(),
            "gamma_det_seq": self.gamma_det_seq.copy(),
            "r_max_det_seq": self.r_max_det_seq.copy(),
            "max_pass_capacity_bits": self.max_pass_capacity_bits,
            "max_pass_capacity_gb": self.max_pass_capacity_gb,
        }
