"""
Phase 2 Unified 6-Policy Benchmark & Vector PDF Figure Generator.

Evaluates frozen SB3 `PPO` and `SAC` checkpoints alongside `Greedy`, `ElevBest`,
`Lyapunov`, and `Oracle` on the exact same frozen `LeoDownlinkEnv` test suite:
  - Sunlight load sweep: rho in {20%, 30%, 40%, 50%, 60%, 70%, 80%}
  - Eclipse battery safety test: rho in {30%, 50%, 70%} with E_init = 47 kJ, E_min = 36 kJ
Exports:
  - `results/tables/phase2_benchmark_summary.csv`
  - Vector PDFs only (`results/figures/fig_phase2_*.pdf`)
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from baselines import (
    ElevThresholdPolicy,
    GreedyPolicy,
    LyapunovDPPPolicy,
    SB3DRLPolicy,
    WaterFillingOraclePolicy,
)
from configs import EnvConfig
from envs import LeoDownlinkEnv
from utils.metrics import EpisodeResult, evaluate_policy
from utils.plotting_phase2 import (
    PHASE2_ORDER,
    plot_phase2_energy_vs_load,
    plot_phase2_trajectories_50pct,
    plot_training_convergence,
)


def load_all_policies(ckpt_dir: Path):
    ppo_zip = ckpt_dir / "ppo_leo_best.zip"
    sac_zip = ckpt_dir / "sac_leo_best.zip"
    if not ppo_zip.exists() or not sac_zip.exists():
        raise FileNotFoundError(
            f"Missing trained checkpoints ({ppo_zip}, {sac_zip}). Run train_phase2_drl.py first."
        )

    return [
        GreedyPolicy(name="Greedy"),
        ElevThresholdPolicy(theta_th_deg=None, name="ElevBest"),
        LyapunovDPPPolicy(v_weight=12.0, bat_weight=0.45, name="Lyapunov"),
        SB3DRLPolicy("PPO", ppo_zip, name="PPO", device="cpu"),
        SB3DRLPolicy("SAC", sac_zip, name="SAC", device="cpu"),
        WaterFillingOraclePolicy(name="Oracle"),
    ]


def main() -> None:
    print("=" * 96)
    print("  LEO Satellite Downlink Energy Control — Phase 2 Unified 6-Method Benchmark")
    print("=" * 96)

    ckpt_dir = PROJECT_ROOT / "checkpoints"
    table_dir = PROJECT_ROOT / "results" / "tables"
    fig_dir = PROJECT_ROOT / "results" / "figures"
    table_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    policies = load_all_policies(ckpt_dir)
    env_sun = LeoDownlinkEnv(EnvConfig(eclipse=False))
    env_ecl = LeoDownlinkEnv(EnvConfig(eclipse=True))

    sweep_loads = np.round(np.linspace(0.20, 0.80, 7), 2)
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
                    "e_total_kj": f"{res.e_total_kj:.4f}",
                    "delivery_pct": f"{res.delivery_ratio * 100.0:.2f}",
                    "sla_met": res.sla_met,
                    "min_e_bat_kj": f"{res.min_e_bat_kj:.3f}",
                    "battery_violated": res.battery_violated,
                    "active_slots": res.active_slots,
                    "avg_active_power_w": f"{res.avg_active_power_w:.2f}",
                }
            )

    lookup_sun = {
        nm: {round(r.load_ratio, 2): r for r in sweep_results[nm]} for nm in sweep_results
    }

    print("\n1) Sunlight Communication Energy E_comm (kJ) & SLA Delivery Check:")
    print("-" * 96)
    print(
        f"{'Load':<15} | {'Greedy':<10} | {'ElevBest':<10} | {'Lyapunov':<10} | "
        f"{'PPO (SB3)':<14} | {'SAC (SB3)':<14} | {'Oracle':<10}"
    )
    print("-" * 96)
    for rho in [0.30, 0.50, 0.70]:
        r_map = {nm: lookup_sun[nm][rho] for nm in PHASE2_ORDER}
        ppo_s = f"{r_map['PPO'].e_comm_kj:5.2f} ({r_map['PPO'].delivery_ratio*100:4.0f}%)"
        sac_s = f"{r_map['SAC'].e_comm_kj:5.2f} ({r_map['SAC'].delivery_ratio*100:4.0f}%)"
        print(
            f"{int(rho*100)}% ({r_map['Oracle'].d_req_gb:.2f} GB) | "
            f"{r_map['Greedy'].e_comm_kj:<10.2f} | {r_map['ElevBest'].e_comm_kj:<10.2f} | "
            f"{r_map['Lyapunov'].e_comm_kj:<10.2f} | {ppo_s:<14} | {sac_s:<14} | "
            f"{r_map['Oracle'].e_comm_kj:<10.2f}"
        )

    sun_50 = {nm: lookup_sun[nm][0.50] for nm in PHASE2_ORDER}
    ecl_50: Dict[str, EpisodeResult] = {}
    for rho in [0.30, 0.50, 0.70]:
        for pol in policies:
            re = evaluate_policy(env_ecl, pol, options={"load_ratio": float(rho), "eclipse": True})
            if round(rho, 2) == 0.50:
                ecl_50[pol.name] = re
            csv_rows.append(
                {
                    "condition": "Eclipse",
                    "load_ratio": f"{rho:.2f}",
                    "d_req_gb": f"{re.d_req_gb:.3f}",
                    "policy": re.policy_name,
                    "e_comm_kj": f"{re.e_comm_kj:.4f}",
                    "e_total_kj": f"{re.e_total_kj:.4f}",
                    "delivery_pct": f"{re.delivery_ratio * 100.0:.2f}",
                    "sla_met": re.sla_met,
                    "min_e_bat_kj": f"{re.min_e_bat_kj:.3f}",
                    "battery_violated": re.battery_violated,
                    "active_slots": re.active_slots,
                    "avg_active_power_w": f"{re.avg_active_power_w:.2f}",
                }
            )

    print("\n2) Eclipse Battery Safety Check (50% Load, E_init=47 kJ, E_min=36 kJ, Budget=11 kJ):")
    print("-" * 96)
    print(
        f"{'Policy':<12} | {'E_comm (kJ)':<12} | {'E_total (kJ)':<12} | "
        f"{'Min E_bat (kJ)':<15} | {'Safety (>=36 kJ)':<16} | {'Active Slots / Avg P'} | {'SLA'}"
    )
    print("-" * 96)
    for nm in PHASE2_ORDER:
        re = ecl_50[nm]
        status = "VIOLATED" if re.battery_violated else "SAFE"
        print(
            f"{nm:<12} | {re.e_comm_kj:<12.2f} | {re.e_total_kj:<12.2f} | "
            f"{re.min_e_bat_kj:<15.2f} | {status:<16} | "
            f"K={re.active_slots:2d}, P={re.avg_active_power_w:5.1f} W    | {re.delivery_ratio*100:6.2f}%"
        )

    summary_csv = table_dir / "phase2_benchmark_summary.csv"
    with summary_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    # Load training curves for Figure 1
    curve_csv = table_dir / "phase2_training_curves.csv"
    curve_rows: List[Dict[str, object]] = []
    if curve_csv.exists():
        with curve_csv.open("r", encoding="utf-8") as f:
            curve_rows = list(csv.DictReader(f))

    saved_pdfs: List[Path] = []
    if curve_rows:
        ref_e50 = {
            "ElevBest": sun_50["ElevBest"].e_comm_kj,
            "Lyapunov": sun_50["Lyapunov"].e_comm_kj,
            "Oracle": sun_50["Oracle"].e_comm_kj,
        }
        saved_pdfs.append(plot_training_convergence(curve_rows, ref_e50, fig_dir))

    saved_pdfs.append(plot_phase2_energy_vs_load(sweep_results, [0.30, 0.50, 0.70], fig_dir))
    saved_pdfs.append(
        plot_phase2_trajectories_50pct(
            sun_50,
            ecl_50,
            env_sun.cfg.e_bat_min_j / 1.0e3,
            env_sun.cfg.e_bat_max_j / 1.0e3,
            fig_dir,
        )
    )

    print("\n" + "-" * 96)
    print(f"[SAVED] Benchmark CSV : {summary_csv}")
    for p in saved_pdfs:
        print(f"[SAVED] Vector PDF    : {p}")
    print("=" * 96)


if __name__ == "__main__":
    main()
