# LEO Satellite-Ground Downlink System Energy Efficiency & Architectural Lightweight Collaboration (`leo_energy_ctrl`)

Research codebase for **System Energy Efficiency (EE, Mbit/J) Optimization and Event-Triggered Architectural Lightweight Large-Small Model Collaboration in LEO Satellite-Ground Downlinks**, strictly aligned with `../基础模型_精简定稿.md`.

## Core Research Positioning
* **Primary Objective (What)**: Maximize **System Energy Efficiency** accounting for both RF communication energy and onboard decision-computation overhead:
  $$\eta_{\text{EE}} = \frac{\sum_{t=1}^{T} B_{\text{sent}}(t)}{\sum_{t=1}^{T} \bigl(E_{\text{comm}}(t) + E_{\text{ctrl}}(t)\bigr)} \quad (\text{Mbit/J})$$
  subject to battery DoD safety ($E_{\text{bat}}(t) \ge E_{\text{bat}}^{\min}$) and pass SLA delivery constraints.
* **Core Methodology (How)**: **Architectural Lightweighting** via event-triggered large-small model collaboration — freezing a near-Oracle lightweight DRL executor (`PPO`, `[128, 128]` MLP, $0.025\,\text{J/slot}$) for nominal slots and triggering a heavy LLM/cognitive planner ($30\,\text{J}$, $1.5\,\text{s}$) only upon out-of-distribution (OOD) anomalies, battery-feasibility conflicts, or semantic mission shifts.

## Directory Structure

```text
leo_energy_ctrl/
├── configs/
│   └── default_config.py        # Immutable dataclass aligned 1-to-1 with Sec. 3 parameters
├── envs/
│   ├── env.py                   # FROZEN Gymnasium-compatible LEO pass environment (Formulas 1–7)
│   └── drl_wrapper.py           # External Phase 2 DRL wrapper (1D dead-zone + P_min=3.5W + PBRS)
├── baselines/
│   ├── base.py                  # Unified BasePolicy interface
│   ├── heuristic.py             # Family 1: GreedyPolicy & ElevThresholdPolicy (ElevBest)
│   ├── oracle.py                # Family 2: WaterFillingOraclePolicy (Exact KKT lower bound)
│   ├── lyapunov.py              # Family 3: LyapunovDPPPolicy (Causal online Drift-Plus-Penalty)
│   └── drl_policies.py          # Family 4: SB3DRLPolicy adapter for frozen PPO & SAC checkpoints
├── agents/
│   └── agent_hook.py            # Phase 3 event-triggered large-small collaborative control shell
├── utils/
│   ├── metrics.py               # Unified rollout evaluator (System EE, E_comm, SLA, DoD, heavy calls)
│   ├── plotting.py              # Phase 1 IEEE verification figure generator
│   └── plotting_phase2.py       # Phase 2 6-method System EE & energy vector PDF figure generator
├── scripts/
│   ├── run_phase1_verify.py     # Phase 1 physical benchmark & System EE verification script
│   ├── train_phase2_drl.py      # Phase 2 SB3 PPO & SAC domain-randomized training script
│   └── run_phase2_benchmark.py  # Phase 2 unified 6-policy evaluation & vector PDF export script
└── results/
    ├── figures/                 # Exported IEEE publication figures (vector PDF)
    └── tables/                  # Exported CSV quantitative benchmark & training curve logs
```

## Quick Start

### Phase 1: Physical Base & Zero-Training Baselines
```powershell
& "D:\Anaconda\python.exe" scripts/run_phase1_verify.py
```

### Phase 2: Lightweight DRL Training & 6-Method Unified Benchmark
```powershell
# 1. Train standard SB3 PPO & SAC (220k timesteps each, randomized load & sunlight/eclipse battery)
$env:OMP_NUM_THREADS="1"; & "D:\Anaconda\envs\deeplearning\python.exe" scripts/train_phase2_drl.py

# 2. Run unified 6-policy evaluation (System EE + Energy + Eclipse Safety) and export vector PDFs
$env:OMP_NUM_THREADS="1"; & "D:\Anaconda\envs\deeplearning\python.exe" scripts/run_phase2_benchmark.py
```
