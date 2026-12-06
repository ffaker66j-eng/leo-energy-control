"""

低轨卫星-地面下行链路能量控制的默认物理与系统参数
Strictly aligned 1-to-1 with Section 3 of `基础模型_精简定稿.md`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Optional


@dataclass(frozen=True)
class EnvConfig:
    """Immutable configuration dataclass for the LEO downlink energy-saving environment."""

    # --- 1. Orbit Geometry Parameters ---
    earth_radius_km: float = 6371.0          # R_E: Earth mean radius (km)
    orbit_altitude_km: float = 550.0         # H: Circular LEO altitude (km)
    grav_param_km3_s2: float = 3.986e5       # mu: Earth gravitational constant (km^3/s^2)
    theta_min_deg: float = 15.0              # Minimum visible elevation angle (deg)
    theta_max_deg: float = 60.0              # Peak zenith pass elevation angle (deg)

    # --- 2. Time Discretization ---
    dt_sec: float = 5.0                      # Delta t: Slot duration (s), yields T=77 slots (385 s)

    # --- 3. Wireless Link Budget Parameters (Ka-band) ---
    carrier_freq_hz: float = 20.0e9          # f_c: Carrier frequency (20 GHz)
    bandwidth_hz: float = 100.0e6            # W: Downlink channel bandwidth (100 MHz)
    tx_gain_dbi: float = 20.0                # G_tx: Satellite transmit antenna gain (dBi)
    rx_gain_dbi: float = 32.0                # G_rx: Ground station receive antenna gain (dBi)
    noise_psd_dbm_hz: float = -170.0         # N_0: Receiver noise PSD (-170 dBm/Hz = 1e-20 W/Hz)
    speed_of_light_m_s: float = 3.0e8        # c: Speed of light (m/s)

    # --- 4. Power & Energy Model Parameters ---
    p_max_w: float = 20.0                    # P_max: Max RF transmit power (W)
    pa_efficiency: float = 0.35              # eta_PA: Power amplifier drain efficiency (-)
    p_act_w: float = 8.0                     # P_act: Active RF/baseband static power (W)
    p_slp_w: float = 1.0                     # P_slp: Sleep/standby power (W)
    p_base_w: float = 5.0                    # P_base: Platform housekeeping power (W)

    # --- 5. Solar Harvesting & Battery Parameters ---
    e_bat_max_j: float = 60.0e3              # E_bat^max: Battery rated capacity (60 kJ)
    e_bat_min_j: float = 36.0e3              # E_bat^min: Safe DoD lower bound (36 kJ, DoD_max=40%)
    e_bat_init_j: float = 47.0e3             # E_bat(1): Initial pass battery energy (47 kJ)
    p_solar_sun_w: float = 35.0              # P_solar^max: Solar harvesting power in sunlight (W)
    eclipse: bool = False                    # True -> Eclipse pass (P_solar=0 W); False -> Sunlight

    # --- 6. Data Traffic & Queue SLA Parameters ---
    load_ratio: float = 0.50                 # Default load ratio relative to full pass capacity (50% -> ~6.34 GB)
    d_req_gb_override: Optional[float] = None  # Optional explicit D_req in decimal GB (1 GB = 8e9 bits)
    dynamic_arrival_rate_bps: float = 0.0    # Mean dynamic arrival rate A(t)/dt (0 in base single-pass mode)
    auto_sleep_on_empty: bool = True         # Modem auto-sleeps within slot once TX buffer drains to 0
    enforce_battery_cutoff: bool = False     # If True, hard BMS forces x(t)=0 when E_bat would drop below E_min

    # --- 7. Reserved Slots: Stochastic Fading zeta(t) & Agent Control Overhead ---
    stochastic_channel: bool = False         # False -> deterministic zeta(t) == 1.0 (Phase 1 & 2 baseline)
    fading_preset: str = "rician_shadowed"   # Reserved fading model for Phase 3
    fading_severity: float = 0.20            # Log-normal / rain-attenuation std scale when stochastic_channel=True
    enable_ctrl_cost: bool = False           # False -> E_ctrl(t)=0, tau_ctrl(t)=0; True -> Phase 3 LLM/light collab
    e_heavy_j: float = 30.0                  # E_heavy: Heavy LLM single-decision energy (J)
    tau_heavy_s: float = 1.5                 # tau_heavy: Heavy LLM single-decision latency (s)
    e_light_j: float = 0.025                 # E_light: Lightweight model single-decision energy (J)
    tau_light_s: float = 0.0                 # tau_light: Lightweight model single-decision latency (s)

    # --- 8. RL Interface & Reward Shaping ---
    normalize_action: bool = False           # If True, Gym action in [-1, 1]^2 maps to (x, p) for PPO/SAC
    reward_energy_scale_j: float = 1000.0    # Scale comm+ctrl energy into kJ for RL reward stability
    penalty_battery_per_kj: float = 5.0      # Penalty weight per kJ below E_bat^min
    penalty_sla_per_gb: float = 20.0         # Terminal penalty weight per undelivered GB at t=T

    @property
    def tx_gain_linear(self) -> float:
        return 10.0 ** (self.tx_gain_dbi / 10.0)

    @property
    def rx_gain_linear(self) -> float:
        return 10.0 ** (self.rx_gain_dbi / 10.0)

    @property
    def noise_psd_w_hz(self) -> float:
        # dBm/Hz -> W/Hz: 10^((dBm - 30) / 10)
        return 10.0 ** ((self.noise_psd_dbm_hz - 30.0) / 10.0)

    @property
    def noise_power_w(self) -> float:
        return self.noise_psd_w_hz * self.bandwidth_hz

    @property
    def p_solar_w(self) -> float:
        return 0.0 if self.eclipse else self.p_solar_sun_w

    @property
    def theta_min_rad(self) -> float:
        return math.radians(self.theta_min_deg)

    @property
    def theta_max_rad(self) -> float:
        return math.radians(self.theta_max_deg)

    def with_updates(self, **kwargs) -> "EnvConfig":
        """Return a new EnvConfig instance with specified fields updated."""
        return replace(self, **kwargs)
