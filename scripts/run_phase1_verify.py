"""
第一阶段端到端物理验证与三系列基准测试运行器.

Tasks performed:
  1) Verify Gymnasium API compliance (`reset`, `step`, `observation_space`, `action_space`,
     plus normalized action mode for Phase 2 PPO/SAC compatibility).
  2) Cross-check pass geometry & link-budget constants against Section 4 of `基础模型_精简定稿.md`.
  3) Evaluate the 4 zero-training baselines across 3 families (`Greedy`, `ElevBest`,
     `Lyapunov`, `Oracle`) over traffic loads rho in [20%, 80%] in both Sunlight and Eclipse.
  4) Export CSV summary tables and 300-DPI IEEE-style verification figures (PNG + PDF).
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np

# Ensure project root is on sys.path when invoked from anywhere
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from baselines import (
    ElevThresholdPolicy,
    GreedyPolicy,
    LyapunovDPPPolicy,
    WaterFillingOraclePolicy,
)
from configs import EnvConfig
from envs import LeoDownlinkEnv
from utils import EpisodeResult, evaluate_policy, generate_phase1_figures


GOLDEN_TABLE = {
    0.30: {"Greedy": 8.99, "ElevBest": 5.90, "Oracle": 4.23, "Oracle_K": 33, "Oracle_P": 5.7},
    0.50: {"Greedy": 12.74, "ElevBest": 10.04, "Oracle": 8.10, "Oracle_K": 50, "Oracle_P": 8.4},
    0.70: {"Greedy": 16.50, "ElevBest": 14.97, "Oracle": 13.41, "Oracle_K": 66, "Oracle_P": 11.4},
}


def verify_gym_interface() -> None:
    """Assert Gymnasium interface invariants for both physical and RL-normalized modes."""
    for norm_mode in (False, True):
        env = LeoDownlinkEnv(EnvConfig(normalize_action=norm_mode))
        obs, info = env.reset(seed=2026)
        assert obs.shape == (8,) and obs.dtype == np.float32, f"Unexpected obs: {obs}"
        assert env.observation_space.contains(obs), f"Initial obs out of bounds: {obs}"

        sample_act = env.action_space.sample()
        assert env.action_space.contains(sample_act), "Sampled action out of action_space"
        next_obs, reward, terminated, truncated, step_info = env.step(sample_act)
        assert next_obs.shape == (8,) and isinstance(reward, float)
        assert isinstance(terminated, bool) and isinstance(truncated, bool)
        assert "e_comm_j" in step_info and "q_gb" in step_info


def build_policies():
    return [
        GreedyPolicy(name="Greedy"),
        ElevThresholdPolicy(theta_th_deg=None, name="ElevBest"),
        LyapunovDPPPolicy(v_weight=12.0, bat_weight=0.45, name="Lyapunov"),
        WaterFillingOraclePolicy(name="Oracle"),
    ]


def main() -> None:
    print("=" * 84)
    print("  LEO Satellite Downlink Energy Control — Phase 1 Physical & Baseline Verification")
    print("=" * 84)

    verify_gym_interface()
    print("[PASS] Gymnasium API check passed (physical & normalized RL action spaces).")

    env_sun = LeoDownlinkEnv(EnvConfig(eclipse=False))
    env_ecl = LeoDownlinkEnv(EnvConfig(eclipse=True))

    print(
        f"[INFO] Pass Geometry : T = {env_sun.T} slots ({env_sun.T * env_sun.cfg.dt_sec:.0f} s), "
        f"d(t) = {env_sun.d_km_seq.min():.2f}–{env_sun.d_km_seq.max():.2f} km, "
        f"elev = {env_sun.elev_deg_seq.min():.2f}°–{env_sun.elev_deg_seq.max():.2f}°"
    )
    print(
        f"[INFO] Link Budget   : Full-power SNR = {env_sun.snr_max_det_db_seq.min():.2f}–"
        f"{env_sun.snr_max_det_db_seq.max():.2f} dB, "
        f"Max Pass Capacity C_max = {env_sun.max_pass_capacity_gb:.2f} GB"
    )

    # 1. Load sweep [0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80] in Sunlight
    sweep_loads = np.round(np.linspace(0.20, 0.80, 7), 2)
    policies = build_policies()
    sweep_results: Dict[str, List[EpisodeResult]] = {p.name: [] for p in policies}
    csv_rows: List[Dict[str, object]] = []

    for rho in sweep_loads:
        for pol in policies:
            res = evaluate_policy(env_sun, pol, options={"load_ratio": float(rho), "eclipse": False})
            sweep_results[pol.name].append(res)
            csv_rows.append(
                {
                    "condition": "Sunlight",
                    "load_ratio": f"{rho:.2f}",
                    "d_req_gb": f"{res.d_req_gb:.3f}",
                    "policy": res.policy_name,
                    "e_comm_kj": f"{res.e_comm_kj:.4f}",
                    "e_ctrl_kj": f"{res.e_ctrl_kj:.4f}",
                    "e_total_kj": f"{res.e_total_kj:.4f}",
                    "system_ee_mbit_j": f"{res.system_ee_mbit_j:.4f}",
                    "delivery_pct": f"{res.delivery_ratio * 100.0:.2f}",
                    "sla_met": res.sla_met,
                    "min_e_bat_kj": f"{res.min_e_bat_kj:.3f}",
                    "battery_violated": res.battery_violated,
                    "active_slots": res.active_slots,
                    "avg_active_power_w": f"{res.avg_active_power_w:.2f}",
                    "heavy_calls": res.heavy_calls,
                }
            )

    # 2. Print Golden Reference Alignment Table (30%, 50%, 70%)
    print("\n" + "-" * 84)
    print("  1) Golden Benchmark Alignment (Communication Energy E_comm in kJ, Sunlight)")
    print("-" * 84)
    header = (
        f"{'Load':<16} | {'Greedy (Ref)':<16} | {'ElevBest (Ref)':<16} | "
        f"{'Lyapunov (Online)':<17} | {'Oracle (Ref)':<16}"
    )
    print(header)
    print("-" * 84)

    lookup_sun = {
        nm: {round(r.load_ratio, 2): r for r in sweep_results[nm]} for nm in sweep_results
    }
    for rho in [0.30, 0.50, 0.70]:
        rg = lookup_sun["Greedy"][rho]
        re = lookup_sun["ElevBest"][rho]
        rl = lookup_sun["Lyapunov"][rho]
        ro = lookup_sun["Oracle"][rho]
        g_ref = GOLDEN_TABLE[rho]
        print(
            f"{int(rho*100)}% ({ro.d_req_gb:.2f} GB)  | "
            f"{rg.e_comm_kj:6.2f} ({g_ref['Greedy']:5.2f})   | "
            f"{re.e_comm_kj:6.2f} ({g_ref['ElevBest']:5.2f})   | "
            f"{rl.e_comm_kj:6.2f} (SLA={int(rl.sla_met)*100:3d}%) | "
            f"{ro.e_comm_kj:6.2f} ({g_ref['Oracle']:5.2f})"
        )
        print(
            f"  [Oracle slots/P] Sim: K={ro.active_slots} slots, P_avg={ro.avg_active_power_w:.1f} W  "
            f"vs. Golden Spec: K={g_ref['Oracle_K']} slots, P_avg={g_ref['Oracle_P']:.1f} W | "
            f"Saving vs Greedy: {(rg.e_comm_kj - ro.e_comm_kj)/rg.e_comm_kj*100:.1f}%"
        )

    # 3. Eclipse Battery Causality Check at 50% Load (and 30%, 70% recorded to CSV)
    sun_50 = {nm: lookup_sun[nm][0.50] for nm in sweep_results}
    ecl_50: Dict[str, EpisodeResult] = {}
    for rho in [0.30, 0.50, 0.70]:
        for pol in policies:
            res_e = evaluate_policy(env_ecl, pol, options={"load_ratio": float(rho), "eclipse": True})
            if round(rho, 2) == 0.50:
                ecl_50[pol.name] = res_e
            csv_rows.append(
                {
                    "condition": "Eclipse",
                    "load_ratio": f"{rho:.2f}",
                    "d_req_gb": f"{res_e.d_req_gb:.3f}",
                    "policy": res_e.policy_name,
                    "e_comm_kj": f"{res_e.e_comm_kj:.4f}",
                    "e_ctrl_kj": f"{res_e.e_ctrl_kj:.4f}",
                    "e_total_kj": f"{res_e.e_total_kj:.4f}",
                    "system_ee_mbit_j": f"{res_e.system_ee_mbit_j:.4f}",
                    "delivery_pct": f"{res_e.delivery_ratio * 100.0:.2f}",
                    "sla_met": res_e.sla_met,
                    "min_e_bat_kj": f"{res_e.min_e_bat_kj:.3f}",
                    "battery_violated": res_e.battery_violated,
                    "active_slots": res_e.active_slots,
                    "avg_active_power_w": f"{res_e.avg_active_power_w:.2f}",
                    "heavy_calls": res_e.heavy_calls,
                }
            )

    print("\n" + "-" * 84)
    print("  2) Eclipse Battery Safety Check (50% Load, E_init=47 kJ, E_min=36 kJ, Budget=11 kJ)")
    print("-" * 84)
    print(
        f"{'Policy':<12} | {'E_comm (kJ)':<12} | {'E_total (kJ)':<12} | "
        f"{'Min E_bat (kJ)':<15} | {'Safety (>=36 kJ)':<16} | {'SLA Delivery'}"
    )
    print("-" * 84)
    for nm in ["Greedy", "ElevBest", "Lyapunov", "Oracle"]:
        re = ecl_50[nm]
        status = "VIOLATED" if re.battery_violated else "SAFE"
        print(
            f"{nm:<12} | {re.e_comm_kj:<12.2f} | {re.e_total_kj:<12.2f} | "
            f"{re.min_e_bat_kj:<15.2f} | {status:<16} | {re.delivery_ratio*100:6.2f}%"
        )

    # 4. Save CSV Table & Generate Figures
    table_dir = PROJECT_ROOT / "results" / "tables"
    fig_dir = PROJECT_ROOT / "results" / "figures"
    table_dir.mkdir(parents=True, exist_ok=True)
    csv_path = table_dir / "phase1_benchmark_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    saved_figs = generate_phase1_figures(
        env=env_sun,
        sweep_loads=sweep_loads,
        sweep_results=sweep_results,
        sun_50=sun_50,
        ecl_50=ecl_50,
        out_dir=fig_dir,
    )

    print("\n" + "-" * 84)
    print(f"[SAVED] Benchmark CSV : {csv_path}")
    for fp in saved_figs:
        print(f"[SAVED] Figure        : {fp}")
    print("=" * 84)


if __name__ == "__main__":
    main()
