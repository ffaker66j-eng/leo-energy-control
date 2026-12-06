"""Episode rollout recorder and quantitative metric aggregator."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np

from baselines.base import BasePolicy
from envs.env import BITS_PER_GB, LeoDownlinkEnv


@dataclass
class EpisodeResult:
    """Complete trajectory and scalar summary of a single-pass rollout."""

    policy_name: str
    load_ratio: float
    d_req_gb: float
    eclipse: bool

    # Scalar summary metrics
    e_comm_kj: float
    e_ctrl_kj: float
    e_total_kj: float
    q_rem_gb: float
    delivery_ratio: float
    sla_met: bool
    min_e_bat_kj: float
    final_e_bat_kj: float
    battery_violated: bool
    battery_violation_kj: float
    active_slots: int
    avg_active_power_w: float
    total_reward: float

    # Slot-wise trajectory arrays (length T or T+1 for states)
    t_sec: np.ndarray          # (T,) slot timestamps [0, 5, ..., 380]
    u_sec: np.ndarray          # (T,) zenith-centered timestamps [-t_half, ..., +t_half]
    d_km: np.ndarray           # (T,)
    elev_deg: np.ndarray       # (T,)
    snr_max_db: np.ndarray     # (T,)
    x_seq: np.ndarray          # (T,)
    p_w_seq: np.ndarray        # (T,)
    rate_mbps_seq: np.ndarray  # (T,)
    e_comm_j_seq: np.ndarray   # (T,)
    q_gb_traj: np.ndarray      # (T+1,) from t=0 to t=T
    e_bat_kj_traj: np.ndarray  # (T+1,) from t=0 to t=T


def evaluate_policy(
    env: LeoDownlinkEnv,
    policy: BasePolicy,
    *,
    seed: int = 42,
    options: Optional[Dict[str, Any]] = None,
) -> EpisodeResult:
    """Run one complete pass of `policy` on `env` and record full metrics & trajectories."""
    obs, info = env.reset(seed=seed, options=options)
    policy.reset(obs, info, env)

    T = env.T
    x_seq = np.zeros(T, dtype=np.int32)
    p_w_seq = np.zeros(T, dtype=np.float64)
    rate_mbps_seq = np.zeros(T, dtype=np.float64)
    e_comm_j_seq = np.zeros(T, dtype=np.float64)
    snr_max_db = np.zeros(T, dtype=np.float64)

    q_gb_traj = np.zeros(T + 1, dtype=np.float64)
    e_bat_kj_traj = np.zeros(T + 1, dtype=np.float64)
    q_gb_traj[0] = info["q_gb"]
    e_bat_kj_traj[0] = info["e_bat_kj"]

    d_req_gb = info["d_req_gb"]
    load_ratio = info["d_req_bits"] / max(env.max_pass_capacity_bits, 1.0)
    eclipse = bool(info["eclipse"])
    total_reward = 0.0

    for k in range(T):
        snr_max_db[k] = info["snr_max_db"]
        act = policy.select_action(obs, info)
        obs, rew, terminated, truncated, info = env.step(act)

        x_seq[k] = info["x"]
        p_w_seq[k] = info["p_w"]
        rate_mbps_seq[k] = info["rate_mbps"]
        e_comm_j_seq[k] = info["e_comm_j"]
        q_gb_traj[k + 1] = info["q_gb"]
        e_bat_kj_traj[k + 1] = info["e_bat_kj"]
        total_reward += rew

        if terminated or truncated:
            break

    active_slots = int(np.sum(x_seq > 0))
    avg_active_power_w = float(np.mean(p_w_seq[x_seq > 0])) if active_slots > 0 else 0.0
    q_rem_gb = float(q_gb_traj[-1])
    delivery_ratio = max(0.0, min(1.0, 1.0 - q_rem_gb / max(d_req_gb, 1e-12)))
    min_e_bat_kj = float(np.min(e_bat_kj_traj))
    e_min_kj = env.cfg.e_bat_min_j / 1.0e3
    battery_violation_kj = max(0.0, e_min_kj - min_e_bat_kj)

    return EpisodeResult(
        policy_name=policy.name,
        load_ratio=load_ratio,
        d_req_gb=d_req_gb,
        eclipse=eclipse,
        e_comm_kj=env.cum_e_comm_j / 1.0e3,
        e_ctrl_kj=env.cum_e_ctrl_j / 1.0e3,
        e_total_kj=env.cum_e_total_j / 1.0e3,
        q_rem_gb=q_rem_gb,
        delivery_ratio=delivery_ratio,
        sla_met=(q_rem_gb <= 1e-5),
        min_e_bat_kj=min_e_bat_kj,
        final_e_bat_kj=float(e_bat_kj_traj[-1]),
        battery_violated=(battery_violation_kj > 1e-5),
        battery_violation_kj=battery_violation_kj,
        active_slots=active_slots,
        avg_active_power_w=avg_active_power_w,
        total_reward=total_reward,
        t_sec=np.arange(T, dtype=np.float64) * env.cfg.dt_sec,
        u_sec=env.u_sec.copy(),
        d_km=env.d_km_seq.copy(),
        elev_deg=env.elev_deg_seq.copy(),
        snr_max_db=snr_max_db,
        x_seq=x_seq,
        p_w_seq=p_w_seq,
        rate_mbps_seq=rate_mbps_seq,
        e_comm_j_seq=e_comm_j_seq,
        q_gb_traj=q_gb_traj,
        e_bat_kj_traj=e_bat_kj_traj,
    )
