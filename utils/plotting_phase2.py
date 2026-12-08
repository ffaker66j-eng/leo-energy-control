"""
IEEE publication-style vector PDF figure generator for Phase 2 (System EE + 6-policy comparison).

Strictly exports vector `.pdf` files only (`fig_phase2_*.pdf`), aligned with the
"System Energy Efficiency (Mbit/J) + Architectural Lightweight Collaboration" positioning.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from utils.metrics import EpisodeResult
from utils.plotting import STYLE_CONFIG

PHASE2_ORDER = ["Greedy", "ElevBest", "Lyapunov", "SAC", "PPO", "Oracle"]

PHASE2_STYLES = {
    "Greedy": {
        "color": "#C0392B",
        "linestyle": "--",
        "marker": "s",
        "lw": 1.65,
        "label": "Greedy (Full Power)",
    },
    "ElevBest": {
        "color": "#D97706",
        "linestyle": "-.",
        "marker": "^",
        "lw": 1.65,
        "label": "ElevBest (Elev. Gate)",
    },
    "Lyapunov": {
        "color": "#1F77B4",
        "linestyle": ":",
        "marker": "o",
        "lw": 1.85,
        "label": "Lyapunov (Online DPP)",
    },
    "SAC": {
        "color": "#C2185B",
        "linestyle": "-",
        "marker": "P",
        "lw": 1.90,
        "label": "SAC (DRL)",
    },
    "PPO": {
        "color": "#7D3C98",
        "linestyle": "-",
        "marker": "v",
        "lw": 1.95,
        "label": "PPO (DRL)",
    },
    "Oracle": {
        "color": "#117A65",
        "linestyle": "-",
        "marker": "D",
        "lw": 1.90,
        "label": "Oracle (Offline KKT Opt.)",
    },
}


def _save_pdf_only(fig: plt.Figure, out_dir: Path, stem: str) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = out_dir / f"{stem}.pdf"
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight", pad_inches=0.10)
    plt.close(fig)
    return pdf_path


def plot_training_convergence(
    curve_rows: List[Dict[str, object]],
    ref_ee50: Dict[str, float],
    out_dir: Path,
) -> Path:
    """Figure 1 (Phase 2): 3-panel training convergence (Return, Delivery %, System EE)."""
    plt.rcParams.update(STYLE_CONFIG)
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.2, 3.8))
    d_req_50_mbit = ref_ee50.get("d_req_50_mbit", 50664.0)

    for algo, col, mk in [("PPO", "#7D3C98", "v"), ("SAC", "#C2185B", "P")]:
        rows = [r for r in curve_rows if str(r["algo"]) == algo]
        if not rows:
            continue
        steps_k = [float(r["timesteps"]) / 1.0e3 for r in rows]
        rews = [float(r["mean_shaped_reward"]) for r in rows]
        deliv = [float(r["mean_delivery_pct"]) for r in rows]
        ee50 = [
            (d_req_50_mbit * min(1.0, d / 100.0)) / max(float(r["e_comm_50_kj"]) * 1.0e3, 1.0)
            for r, d in zip(rows, deliv)
        ]

        ax1.plot(steps_k, rews, color=col, marker=mk, markersize=4.2, lw=1.8, label=f"{algo} (DRL)")
        ax2.plot(steps_k, deliv, color=col, marker=mk, markersize=4.2, lw=1.8, label=f"{algo} (DRL)")
        ax3.plot(steps_k, ee50, color=col, marker=mk, markersize=4.2, lw=1.8, label=f"{algo} (DRL)")

    ax1.set_title("(a) Validation Shaped Return", pad=10)
    ax1.set_xlabel("Training Timesteps ($\\times 10^3$)")
    ax1.set_ylabel("Mean Episode Return")
    ax1.grid(True, linestyle=":", alpha=0.55)
    ax1.legend(loc="lower right", frameon=True, framealpha=0.92)

    ax2.axhline(100.0, color="#117A65", linestyle="--", lw=1.2, label="100% SLA Target")
    ax2.set_title("(b) Pass Data Delivery Rate", pad=10)
    ax2.set_xlabel("Training Timesteps ($\\times 10^3$)")
    ax2.set_ylabel("Mean Delivery Ratio (%)")
    ax2.set_ylim(0, 105)
    ax2.grid(True, linestyle=":", alpha=0.55)
    ax2.legend(loc="lower right", frameon=True, framealpha=0.92)

    if "Oracle" in ref_ee50:
        ax3.axhline(
            ref_ee50["Oracle"],
            color=PHASE2_STYLES["Oracle"]["color"],
            linestyle="--",
            lw=1.4,
            label=f"Oracle Opt. ({ref_ee50['Oracle']:.2f} Mbit/J)",
        )
    if "Lyapunov" in ref_ee50:
        ax3.axhline(
            ref_ee50["Lyapunov"],
            color=PHASE2_STYLES["Lyapunov"]["color"],
            linestyle=":",
            lw=1.5,
            label=f"Lyapunov ({ref_ee50['Lyapunov']:.2f} Mbit/J)",
        )
    if "ElevBest" in ref_ee50:
        ax3.axhline(
            ref_ee50["ElevBest"],
            color=PHASE2_STYLES["ElevBest"]["color"],
            linestyle="-.",
            lw=1.3,
            label=f"ElevBest ({ref_ee50['ElevBest']:.2f} Mbit/J)",
        )

    ax3.set_title("(c) Eval System EE $\\eta_{\\mathrm{EE}}$ at 50% Load", pad=10)
    ax3.set_xlabel("Training Timesteps ($\\times 10^3$)")
    ax3.set_ylabel("System EE $\\eta_{\\mathrm{EE}}$ (Mbit/J)")
    ax3.set_ylim(4.2, 6.75)
    ax3.grid(True, linestyle=":", alpha=0.55)
    ax3.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=8.0)

    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    return _save_pdf_only(fig, out_dir, "fig_phase2_training_convergence")


def plot_phase2_energy_vs_load(
    sweep_results: Dict[str, List[EpisodeResult]],
    key_loads: List[float],
    out_dir: Path,
) -> Path:
    """Figure 2 (Phase 2): System Energy Efficiency (primary objective) & Energy vs. Load."""
    plt.rcParams.update(STYLE_CONFIG)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.55))

    for name in PHASE2_ORDER:
        res_list = sweep_results[name]
        loads_pct = [r.load_ratio * 100.0 for r in res_list]
        ee_vals = [r.system_ee_mbit_j for r in res_list]
        e_kj = [r.e_comm_kj for r in res_list]
        st = PHASE2_STYLES[name]

        # Panel (a): Primary Objective — System Energy Efficiency (Mbit/J)
        ax1.plot(
            loads_pct,
            ee_vals,
            color=st["color"],
            linestyle=st["linestyle"],
            marker=st["marker"],
            markersize=5.0,
            lw=st["lw"],
            label=st["label"],
        )

        # Panel (b): Physical Communication Energy Consumption (kJ)
        ax2.plot(
            loads_pct,
            e_kj,
            color=st["color"],
            linestyle=st["linestyle"],
            marker=st["marker"],
            markersize=5.0,
            lw=st["lw"],
            label=st["label"],
        )

    ax1.set_xlabel("Normalized Pass Traffic Load $\\rho = D_{\\mathrm{req}} / C_{\\max}$ (%)")
    ax1.set_ylabel("System Energy Efficiency $\\eta_{\\mathrm{EE}}$ (Mbit/J)")
    ax1.set_xlim(17, 83)
    ax1.set_ylim(2.7, 8.05)
    ax1.grid(True, linestyle=":", alpha=0.55)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.93, fontsize=8.4)
    ax1.set_title("(a) System Energy Efficiency vs. Traffic Load", pad=11)

    ax2.set_xlabel("Normalized Pass Traffic Load $\\rho = D_{\\mathrm{req}} / C_{\\max}$ (%)")
    ax2.set_ylabel("Communication Energy $E_{\\mathrm{comm}}$ (kJ)")
    ax2.set_xlim(17, 83)
    ax2.grid(True, linestyle=":", alpha=0.55)
    ax2.legend(loc="upper left", frameon=True, framealpha=0.93, fontsize=8.4)
    ax2.set_title("(b) Communication Energy vs. Traffic Load", pad=11)

    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    return _save_pdf_only(fig, out_dir, "fig_phase2_energy_vs_load")


def plot_phase2_trajectories_50pct(
    sun_50: Dict[str, EpisodeResult],
    ecl_50: Dict[str, EpisodeResult],
    e_min_kj: float,
    e_max_kj: float,
    out_dir: Path,
) -> Path:
    """Figure 3 (Phase 2): 4-panel time-series comparison at 50% load for all 6 policies."""
    plt.rcParams.update(STYLE_CONFIG)
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 7.5))
    ax_p, ax_q, ax_bsun, ax_becl = axes.flatten()

    sample_res = sun_50["Oracle"]
    T = len(sample_res.t_sec)
    t_slot = sample_res.t_sec
    t_edge = np.arange(T + 1) * (t_slot[1] - t_slot[0])

    for name in PHASE2_ORDER:
        st = PHASE2_STYLES[name]
        rs = sun_50[name]
        re = ecl_50[name]

        ax_p.step(
            t_slot,
            rs.p_w_seq,
            where="post",
            color=st["color"],
            linestyle=st["linestyle"],
            lw=st["lw"],
            label=f"{name} ({rs.system_ee_mbit_j:.2f} Mbit/J)",
        )

        ax_q.plot(
            t_edge,
            rs.q_gb_traj,
            color=st["color"],
            linestyle=st["linestyle"],
            lw=st["lw"],
            label=name,
        )

        ax_bsun.plot(
            t_edge,
            rs.e_bat_kj_traj,
            color=st["color"],
            linestyle=st["linestyle"],
            lw=st["lw"],
            label=f"{name} (min {rs.min_e_bat_kj:.1f} kJ)",
        )

        tag = "VIOL" if re.battery_violated else "SAFE"
        ax_becl.plot(
            t_edge,
            re.e_bat_kj_traj,
            color=st["color"],
            linestyle=st["linestyle"],
            lw=st["lw"],
            label=f"{name} ({re.min_e_bat_kj:.2f} kJ, {tag})",
        )

    ax_p.set_title("(a) RF Transmit Power Schedule $p(t)$ (50% Sunlight Load)", pad=9)
    ax_p.set_xlabel("Pass Time $t$ (s)")
    ax_p.set_ylabel("RF Power $p(t)$ (W)")
    ax_p.set_xlim(0, t_edge[-1])
    ax_p.set_ylim(-0.8, 22.8)
    ax_p.grid(True, linestyle=":", alpha=0.55)
    ax_p.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=8.0)

    ax_q.set_title(f"(b) Onboard Data Queue Backlog $Q(t)$ ($D_{{\\mathrm{{req}}}}={sample_res.d_req_gb:.2f}$ GB)", pad=9)
    ax_q.set_xlabel("Pass Time $t$ (s)")
    ax_q.set_ylabel("Data Backlog $Q(t)$ (GB)")
    ax_q.set_xlim(0, t_edge[-1])
    ax_q.set_ylim(-0.2, sample_res.d_req_gb * 1.08)
    ax_q.grid(True, linestyle=":", alpha=0.55)
    ax_q.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=8.4)

    for ax_b, title_str in [
        (ax_bsun, "(c) Battery Energy $E_{\\mathrm{bat}}(t)$ in Sunlight ($P_{\\mathrm{solar}}=35$ W)"),
        (ax_becl, "(d) Battery Energy $E_{\\mathrm{bat}}(t)$ in Eclipse ($P_{\\mathrm{solar}}=0$ W)"),
    ]:
        ax_b.axhline(
            e_min_kj,
            color="#B03A2E",
            linestyle=":",
            lw=1.4,
            label=f"$E_{{\\mathrm{{bat}}}}^{{\\min}}={e_min_kj:.0f}$ kJ",
        )
        ax_b.axhspan(28.0, e_min_kj, color="#FADBD8", alpha=0.38)
        ax_b.set_title(title_str, pad=9)
        ax_b.set_xlabel("Pass Time $t$ (s)")
        ax_b.set_ylabel("Battery Energy $E_{\\mathrm{bat}}(t)$ (kJ)")
        ax_b.set_xlim(0, t_edge[-1])
        ax_b.grid(True, linestyle=":", alpha=0.55)

    ax_bsun.axhline(e_max_kj, color="#555555", linestyle="--", lw=1.0)
    ax_bsun.set_ylim(34.0, 62.0)
    ax_bsun.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=8.0, ncol=2)

    ax_becl.set_ylim(31.0, 49.2)
    ax_becl.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.9)

    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.97))
    return _save_pdf_only(fig, out_dir, "fig_phase2_trajectories_50pct")
