"""
IEEE publication-style vector PDF figure generator for Phase 2 (6-policy comparison).

Strictly exports vector `.pdf` files only (`fig_phase2_*.pdf`), per user specification.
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

PHASE2_ORDER = ["Greedy", "ElevBest", "Lyapunov", "PPO", "SAC", "Oracle"]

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
    "PPO": {
        "color": "#7D3C98",
        "linestyle": "-",
        "marker": "v",
        "lw": 1.90,
        "label": "PPO (DRL)",
    },
    "SAC": {
        "color": "#C2185B",
        "linestyle": "-",
        "marker": "P",
        "lw": 1.95,
        "label": "SAC (DRL)",
    },
    "Oracle": {
        "color": "#117A65",
        "linestyle": "-",
        "marker": "D",
        "lw": 1.90,
        "label": "Oracle (Offline KKT LB)",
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
    ref_e50_kj: Dict[str, float],
    out_dir: Path,
) -> Path:
    """Figure 1 (Phase 2): 3-panel training convergence of SB3 PPO and SAC."""
    plt.rcParams.update(STYLE_CONFIG)
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.2, 3.7))

    for algo, col, mk in [("PPO", "#7D3C98", "v"), ("SAC", "#C2185B", "P")]:
        rows = [r for r in curve_rows if str(r["algo"]) == algo]
        if not rows:
            continue
        steps_k = [float(r["timesteps"]) / 1.0e3 for r in rows]
        rews = [float(r["mean_shaped_reward"]) for r in rows]
        deliv = [float(r["mean_delivery_pct"]) for r in rows]
        e50 = [float(r["e_comm_50_kj"]) for r in rows]

        ax1.plot(steps_k, rews, color=col, marker=mk, markersize=4.2, lw=1.8, label=f"{algo} (DRL)")
        ax2.plot(steps_k, deliv, color=col, marker=mk, markersize=4.2, lw=1.8, label=f"{algo} (DRL)")
        ax3.plot(steps_k, e50, color=col, marker=mk, markersize=4.2, lw=1.8, label=f"{algo} (DRL)")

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

    # Reference lines on Panel (c)
    if "ElevBest" in ref_e50_kj:
        ax3.axhline(
            ref_e50_kj["ElevBest"],
            color=PHASE2_STYLES["ElevBest"]["color"],
            linestyle="-.",
            lw=1.3,
            label=f"ElevBest ({ref_e50_kj['ElevBest']:.2f} kJ)",
        )
    if "Lyapunov" in ref_e50_kj:
        ax3.axhline(
            ref_e50_kj["Lyapunov"],
            color=PHASE2_STYLES["Lyapunov"]["color"],
            linestyle=":",
            lw=1.5,
            label=f"Lyapunov ({ref_e50_kj['Lyapunov']:.2f} kJ)",
        )
    if "Oracle" in ref_e50_kj:
        ax3.axhline(
            ref_e50_kj["Oracle"],
            color=PHASE2_STYLES["Oracle"]["color"],
            linestyle="--",
            lw=1.4,
            label=f"Oracle LB ({ref_e50_kj['Oracle']:.2f} kJ)",
        )

    ax3.set_title("(c) Eval $E_{\\mathrm{comm}}$ at 50% Load", pad=10)
    ax3.set_xlabel("Training Timesteps ($\\times 10^3$)")
    ax3.set_ylabel("Comm. Energy $E_{\\mathrm{comm}}$ (kJ)")
    ax3.set_ylim(6.8, 13.5)
    ax3.grid(True, linestyle=":", alpha=0.55)
    ax3.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=8.3)

    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    return _save_pdf_only(fig, out_dir, "fig_phase2_training_convergence")


def plot_phase2_energy_vs_load(
    sweep_results: Dict[str, List[EpisodeResult]],
    key_loads: List[float],
    out_dir: Path,
) -> Path:
    """Figure 2 (Phase 2): 6-policy energy-vs-load curve & relative energy saving bars."""
    plt.rcParams.update(STYLE_CONFIG)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.5))

    for name in PHASE2_ORDER:
        res_list = sweep_results[name]
        loads_pct = [r.load_ratio * 100.0 for r in res_list]
        e_kj = [r.e_comm_kj for r in res_list]
        st = PHASE2_STYLES[name]
        ax1.plot(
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
    ax1.set_ylabel("Communication Energy $E_{\\mathrm{comm}}$ (kJ)")
    ax1.set_xlim(17, 83)
    ax1.grid(True, linestyle=":", alpha=0.55)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.93, fontsize=8.6)
    ax1.set_title("(a) Communication Energy Across 4 Baseline Families", pad=11)

    # Panel (b): Grouped bar chart of energy saving vs Greedy at 30%, 50%, 70%
    compare_names = ["ElevBest", "Lyapunov", "PPO", "SAC", "Oracle"]
    x_pos = np.arange(len(key_loads))
    bar_w = 0.155
    lookup: Dict[str, Dict[float, EpisodeResult]] = {
        nm: {round(r.load_ratio, 2): r for r in sweep_results[nm]} for nm in sweep_results
    }

    for idx, nm in enumerate(compare_names):
        savings = []
        for rho in key_loads:
            rk = round(rho, 2)
            e_g = lookup["Greedy"][rk].e_comm_kj
            e_c = lookup[nm][rk].e_comm_kj
            savings.append((e_g - e_c) / e_g * 100.0)
        offset = (idx - 2) * bar_w
        bars = ax2.bar(
            x_pos + offset,
            savings,
            width=bar_w,
            color=PHASE2_STYLES[nm]["color"],
            alpha=0.88,
            edgecolor="#222222",
            linewidth=0.65,
            label=PHASE2_STYLES[nm]["label"],
        )
        for b in bars:
            hv = b.get_height()
            ax2.text(
                b.get_x() + b.get_width() / 2.0,
                hv + 0.6,
                f"{hv:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.3,
            )

    tick_labels = [
        f"{int(round(rho * 100))}%\n({lookup['Oracle'][round(rho, 2)].d_req_gb:.2f} GB)"
        for rho in key_loads
    ]
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(tick_labels)
    ax2.set_ylabel("Energy Saving vs. Greedy (%)")
    ax2.set_ylim(0, 62)
    ax2.grid(True, axis="y", linestyle=":", alpha=0.55)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.93, fontsize=8.3)
    ax2.set_title("(b) Relative Energy Saving (%) vs. Greedy", pad=11)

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
            label=f"{name} ({rs.e_comm_kj:.2f} kJ)",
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

    ax_p.set_title("(a) RF Transmit Power Schedule $p(t)$ (50% Sunlight Load)")
    ax_p.set_xlabel("Pass Time $t$ (s)")
    ax_p.set_ylabel("RF Power $p(t)$ (W)")
    ax_p.set_xlim(0, t_edge[-1])
    ax_p.set_ylim(-0.8, 22.5)
    ax_p.grid(True, linestyle=":", alpha=0.55)
    ax_p.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=8.2)

    ax_q.set_title(f"(b) Onboard Data Queue Backlog $Q(t)$ ($D_{{\\mathrm{{req}}}}={sample_res.d_req_gb:.2f}$ GB)")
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
        ax_b.set_title(title_str)
        ax_b.set_xlabel("Pass Time $t$ (s)")
        ax_b.set_ylabel("Battery Energy $E_{\\mathrm{bat}}(t)$ (kJ)")
        ax_b.set_xlim(0, t_edge[-1])
        ax_b.grid(True, linestyle=":", alpha=0.55)

    ax_bsun.axhline(e_max_kj, color="#555555", linestyle="--", lw=1.0)
    ax_bsun.set_ylim(34.0, 62.0)
    ax_bsun.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=8.0, ncol=2)

    ax_becl.set_ylim(31.0, 49.2)
    ax_becl.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.9)

    fig.tight_layout()
    return _save_pdf_only(fig, out_dir, "fig_phase2_trajectories_50pct")
