"""
IEEE journal-style plotting suite for Phase 1 physical verification & baseline comparison.

Exports both 300-DPI PNG rasters and vector PDFs suitable for IEEE CL / WCL / TGCN / TVT.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from envs.env import LeoDownlinkEnv
from utils.metrics import EpisodeResult

# Clean IEEE Transactions / Letters style settings
STYLE_CONFIG = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 10.5,
    "axes.labelsize": 11,
    "axes.titlesize": 11.5,
    "legend.fontsize": 9.2,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "axes.linewidth": 0.9,
    "grid.linewidth": 0.5,
    "lines.linewidth": 1.8,
}

POLICY_STYLES = {
    "Greedy": {
        "color": "#C0392B",
        "linestyle": "--",
        "marker": "s",
        "label": "Greedy (Full Power)",
    },
    "ElevBest": {
        "color": "#D97706",
        "linestyle": "-.",
        "marker": "^",
        "label": "ElevBest (Elev. Gate)",
    },
    "Lyapunov": {
        "color": "#1F77B4",
        "linestyle": "-",
        "marker": "o",
        "label": "Lyapunov (Online DPP)",
    },
    "Oracle": {
        "color": "#117A65",
        "linestyle": "-",
        "marker": "D",
        "label": "Oracle (Offline KKT LB)",
    },
}

# Golden reference values from Section 4 of `基础模型_精简定稿.md`
GOLDEN_REF = {
    "Greedy": {0.30: 8.99, 0.50: 12.74, 0.70: 16.50},
    "ElevBest": {0.30: 5.90, 0.50: 10.04, 0.70: 14.97},
    "Oracle": {0.30: 4.23, 0.50: 8.10, 0.70: 13.41},
}


def _save_both(fig: plt.Figure, out_dir: Path, stem: str) -> List[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / f"{stem}.png"
    pdf_path = out_dir / f"{stem}.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    return [png_path, pdf_path]


def plot_pass_physics(env: LeoDownlinkEnv, out_dir: Path) -> List[Path]:
    """Figure 1: LEO pass geometry (slant range & elevation) and Ka-band link profile."""
    plt.rcParams.update(STYLE_CONFIG)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.8))

    t_sec = np.arange(env.T) * env.cfg.dt_sec
    d_km = env.d_km_seq
    elev = env.elev_deg_seq
    snr_db = env.snr_max_det_db_seq
    r_mbps = env.r_max_det_seq / 1.0e6

    # Panel (a): Slant range & elevation angle
    c_d = "#1B4F72"
    c_el = "#B03A2E"
    l1 = ax1.plot(t_sec, d_km, color=c_d, lw=2.0, label="Slant Range $d(t)$")
    ax1.set_xlabel("Pass Time $t$ (s)")
    ax1.set_ylabel("Slant Range $d(t)$ (km)", color=c_d)
    ax1.tick_params(axis="y", labelcolor=c_d)
    ax1.set_xlim(0, t_sec[-1])
    ax1.set_ylim(550, 1620)
    ax1.grid(True, linestyle=":", alpha=0.55)

    ax1_r = ax1.twinx()
    l2 = ax1_r.plot(t_sec, elev, color=c_el, linestyle="--", lw=1.9, label=r"Elevation $\theta(t)$")
    ax1_r.set_ylabel(r"Elevation Angle $\theta(t)$ (deg)", color=c_el)
    ax1_r.tick_params(axis="y", labelcolor=c_el)
    ax1_r.set_ylim(10, 66)

    lines = l1 + l2
    labels = [ln.get_label() for ln in lines]
    ax1.legend(lines, labels, loc="upper right", frameon=True, framealpha=0.92)
    ax1.set_title(
        f"(a) LEO Pass Geometry ($H=550$ km, $T={env.T}$ slots)\n"
        f"$d(t) \\in [{d_km.min():.1f}, {d_km.max():.1f}]$ km, "
        f"$\\theta(t) \\in [{elev.min():.0f}^\\circ, {elev.max():.0f}^\\circ]$"
    )

    # Panel (b): Full-power SNR & Shannon max rate
    c_snr = "#117A65"
    c_rate = "#6C3483"
    l3 = ax2.plot(t_sec, snr_db, color=c_snr, lw=2.0, label=r"Max SNR ($P_{\max}=20$ W)")
    ax2.set_xlabel("Pass Time $t$ (s)")
    ax2.set_ylabel("Full-Power Received SNR (dB)", color=c_snr)
    ax2.tick_params(axis="y", labelcolor=c_snr)
    ax2.set_xlim(0, t_sec[-1])
    ax2.set_ylim(2.0, 11.8)
    ax2.grid(True, linestyle=":", alpha=0.55)

    ax2_r = ax2.twinx()
    l4 = ax2_r.plot(t_sec, r_mbps, color=c_rate, linestyle="-.", lw=1.9, label=r"Max Rate $R_{\max}(t)$")
    ax2_r.set_ylabel("Max Shannon Rate $R_{\\max}(t)$ (Mbps)", color=c_rate)
    ax2_r.tick_params(axis="y", labelcolor=c_rate)
    ax2_r.set_ylim(140, 390)

    lines2 = l3 + l4
    labels2 = [ln.get_label() for ln in lines2]
    ax2.legend(lines2, labels2, loc="upper right", frameon=True, framealpha=0.92)
    ax2.set_title(
        f"(b) Ka-Band Link Profile ($W=100$ MHz)\n"
        f"SNR $\\in [{snr_db.min():.1f}, {snr_db.max():.1f}]$ dB, "
        f"$C_{{\\max}} = {env.max_pass_capacity_gb:.2f}$ GB"
    )

    fig.tight_layout()
    return _save_both(fig, out_dir, "fig1_pass_physics_profile")


def plot_energy_vs_load(
    sweep_loads: np.ndarray,
    sweep_results: Dict[str, List[EpisodeResult]],
    key_loads: List[float],
    out_dir: Path,
) -> List[Path]:
    """Figure 2: Communication energy vs. traffic load + golden benchmark verification."""
    plt.rcParams.update(STYLE_CONFIG)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.1))

    # Panel (a): Continuous sweep + Golden standard stars
    for name in ["Greedy", "ElevBest", "Lyapunov", "Oracle"]:
        res_list = sweep_results[name]
        loads_pct = [r.load_ratio * 100.0 for r in res_list]
        e_kj = [r.e_comm_kj for r in res_list]
        st = POLICY_STYLES[name]
        ax1.plot(
            loads_pct,
            e_kj,
            color=st["color"],
            linestyle=st["linestyle"],
            marker=st["marker"],
            markersize=5.2,
            label=st["label"],
        )

    # Overlay golden benchmark reference points from Section 4 of `基础模型_精简定稿.md`
    golden_x, golden_y = [], []
    for name, ref_map in GOLDEN_REF.items():
        for rho, val_kj in ref_map.items():
            golden_x.append(rho * 100.0)
            golden_y.append(val_kj)
    ax1.scatter(
        golden_x,
        golden_y,
        marker="*",
        s=115,
        facecolors="none",
        edgecolors="#111111",
        linewidths=1.2,
        zorder=6,
        label="Golden Spec Ref. (Sec. 4)",
    )

    ax1.set_xlabel("Normalized Pass Traffic Load $\\rho = D_{\\mathrm{req}} / C_{\\max}$ (%)")
    ax1.set_ylabel("Communication Energy $E_{\\mathrm{comm}}$ (kJ)")
    ax1.set_xlim(17, 83)
    ax1.grid(True, linestyle=":", alpha=0.55)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.93)
    ax1.set_title("(a) Communication Energy vs. Traffic Load")

    # Panel (b): Energy saving percentage relative to Greedy at 30%, 50%, 70%
    x_pos = np.arange(len(key_loads))
    bar_w = 0.24
    compare_names = ["ElevBest", "Lyapunov", "Oracle"]

    # Map load -> result for quick lookup
    lookup: Dict[str, Dict[float, EpisodeResult]] = {
        nm: {round(r.load_ratio, 2): r for r in sweep_results[nm]} for nm in sweep_results
    }

    for idx, nm in enumerate(compare_names):
        savings = []
        for rho in key_loads:
            rk = round(rho, 2)
            e_g = lookup["Greedy"][rk].e_comm_kj
            e_cur = lookup[nm][rk].e_comm_kj
            savings.append((e_g - e_cur) / e_g * 100.0)
        offset = (idx - 1) * bar_w
        bars = ax2.bar(
            x_pos + offset,
            savings,
            width=bar_w,
            color=POLICY_STYLES[nm]["color"],
            alpha=0.88,
            edgecolor="#222222",
            linewidth=0.7,
            label=POLICY_STYLES[nm]["label"],
        )
        for b in bars:
            h_val = b.get_height()
            ax2.text(
                b.get_x() + b.get_width() / 2.0,
                h_val + 0.8,
                f"{h_val:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8.3,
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
    ax2.legend(loc="upper right", frameon=True, framealpha=0.93)
    ax2.set_title("(b) Relative Energy Saving at Standard Loads")

    fig.tight_layout()
    return _save_both(fig, out_dir, "fig2_energy_vs_load")


def plot_slot_trajectories(
    sun_results: Dict[str, EpisodeResult],
    ecl_results: Dict[str, EpisodeResult],
    e_min_kj: float,
    e_max_kj: float,
    out_dir: Path,
) -> List[Path]:
    """Figure 3: 4-panel time-series trajectories at 50% load (Power, Queue, Sunlight & Eclipse Battery)."""
    plt.rcParams.update(STYLE_CONFIG)
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.2))
    ax_p, ax_q, ax_bsun, ax_becl = axes.flatten()

    sample_res = sun_results["Oracle"]
    T = len(sample_res.t_sec)
    t_slot = sample_res.t_sec
    t_edge = np.arange(T + 1) * (t_slot[1] - t_slot[0])

    for name in ["Greedy", "ElevBest", "Lyapunov", "Oracle"]:
        st = POLICY_STYLES[name]
        rs = sun_results[name]
        re = ecl_results[name]

        # (a) RF Transmit power p(t)
        ax_p.step(
            t_slot,
            rs.p_w_seq,
            where="post",
            color=st["color"],
            linestyle=st["linestyle"],
            lw=1.75,
            label=f"{name} ({rs.e_comm_kj:.2f} kJ)",
        )

        # (b) Remaining data queue Q(t)
        ax_q.plot(
            t_edge,
            rs.q_gb_traj,
            color=st["color"],
            linestyle=st["linestyle"],
            lw=1.85,
            label=st["label"],
        )

        # (c) Battery state in Sunlight (P_solar = 35 W)
        ax_bsun.plot(
            t_edge,
            rs.e_bat_kj_traj,
            color=st["color"],
            linestyle=st["linestyle"],
            lw=1.85,
            label=f"{name} (min {rs.min_e_bat_kj:.1f} kJ)",
        )

        # (d) Battery state in Eclipse (P_solar = 0 W)
        viol_tag = " [VIOLATED]" if re.battery_violated else " [SAFE]"
        ax_becl.plot(
            t_edge,
            re.e_bat_kj_traj,
            color=st["color"],
            linestyle=st["linestyle"],
            lw=1.85,
            label=f"{name} (min {re.min_e_bat_kj:.2f} kJ){viol_tag}",
        )

    ax_p.set_title("(a) RF Transmit Power Schedule $p(t)$ (50% Load)")
    ax_p.set_xlabel("Pass Time $t$ (s)")
    ax_p.set_ylabel("RF Power $p(t)$ (W)")
    ax_p.set_xlim(0, t_edge[-1])
    ax_p.set_ylim(-0.8, 22.0)
    ax_p.grid(True, linestyle=":", alpha=0.55)
    ax_p.legend(loc="upper right", frameon=True, framealpha=0.92)

    ax_q.set_title(f"(b) Onboard Data Queue Backlog $Q(t)$ ($D_{{\\mathrm{{req}}}}={sample_res.d_req_gb:.2f}$ GB)")
    ax_q.set_xlabel("Pass Time $t$ (s)")
    ax_q.set_ylabel("Data Backlog $Q(t)$ (GB)")
    ax_q.set_xlim(0, t_edge[-1])
    ax_q.set_ylim(-0.2, sample_res.d_req_gb * 1.08)
    ax_q.grid(True, linestyle=":", alpha=0.55)
    ax_q.legend(loc="upper right", frameon=True, framealpha=0.92)

    for ax_b, title_str in [
        (ax_bsun, "(c) Battery Energy $E_{\\mathrm{bat}}(t)$ in Sunlight ($P_{\\mathrm{solar}}=35$ W)"),
        (ax_becl, "(d) Battery Energy $E_{\\mathrm{bat}}(t)$ in Eclipse ($P_{\\mathrm{solar}}=0$ W)"),
    ]:
        ax_b.axhline(e_min_kj, color="#B03A2E", linestyle=":", lw=1.5, label=f"$E_{{\\mathrm{{bat}}}}^{{\\min}}={e_min_kj:.0f}$ kJ")
        ax_b.axhspan(28.0, e_min_kj, color="#FADBD8", alpha=0.38)
        ax_b.set_title(title_str)
        ax_b.set_xlabel("Pass Time $t$ (s)")
        ax_b.set_ylabel("Battery Energy $E_{\\mathrm{bat}}(t)$ (kJ)")
        ax_b.set_xlim(0, t_edge[-1])
        ax_b.grid(True, linestyle=":", alpha=0.55)

    ax_bsun.axhline(e_max_kj, color="#555555", linestyle="--", lw=1.1)
    ax_bsun.set_ylim(34.0, 62.0)
    ax_bsun.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=8.6)

    ax_becl.set_ylim(31.0, 48.8)
    ax_becl.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=8.3)

    fig.tight_layout()
    return _save_both(fig, out_dir, "fig3_slot_trajectories_50pct")


def generate_phase1_figures(
    env: LeoDownlinkEnv,
    sweep_loads: np.ndarray,
    sweep_results: Dict[str, List[EpisodeResult]],
    sun_50: Dict[str, EpisodeResult],
    ecl_50: Dict[str, EpisodeResult],
    out_dir: Path,
) -> List[Path]:
    """Generate the complete Phase 1 verification figure set."""
    saved: List[Path] = []
    saved.extend(plot_pass_physics(env, out_dir))
    saved.extend(plot_energy_vs_load(sweep_loads, sweep_results, [0.30, 0.50, 0.70], out_dir))
    saved.extend(
        plot_slot_trajectories(
            sun_50,
            ecl_50,
            env.cfg.e_bat_min_j / 1.0e3,
            env.cfg.e_bat_max_j / 1.0e3,
            out_dir,
        )
    )
    return saved
