# LEO Satellite-Ground Downlink Energy-Saving Control (`leo_energy_ctrl`)

Research codebase for **LEO satellite-ground downlink energy-efficient control and LLM/lightweight collaborative decision-making**, strictly built on the **"4 Hard Bones + 7 Core Formulas"** benchmark specification (`../基础模型_精简定稿.md`).

## Directory Structure

```text
leo_energy_ctrl/
├── configs/
│   └── default_config.py        # Immutable dataclass aligned 1-to-1 with Sec. 3 parameters
├── envs/
│   └── env.py                   # Standard Gymnasium-compatible LEO pass environment (Formulas 1–7)
├── baselines/
│   ├── base.py                  # Unified BasePolicy interface
│   ├── heuristic.py             # Family 1: GreedyPolicy & ElevThresholdPolicy (ElevBest)
│   ├── oracle.py                # Family 2: WaterFillingOraclePolicy (Exact KKT lower bound)
│   └── lyapunov.py              # Family 3: LyapunovDPPPolicy (Causal online Drift-Plus-Penalty)
├── agents/
│   └── agent_hook.py            # Reserved Phase 2 (lightweight DRL) & Phase 3 (LLM collab) hook
├── utils/
│   ├── metrics.py               # Episode trajectory recorder & SLA/battery safety evaluator
│   └── plotting.py              # IEEE Transactions/Letters publication figure generator
├── scripts/
│   └── run_phase1_verify.py     # End-to-end physical benchmark verification & plotting script
└── results/
    ├── figures/                 # Exported 300-DPI PNG & vector PDF figures
    └── tables/                  # Exported CSV quantitative benchmark summaries
```

## Quick Start

```powershell
& "D:\Anaconda\python.exe" scripts/run_phase1_verify.py
```

## Roadmap

1. **Phase 1 (Current)**: Frozen physical environment (`envs/env.py`) + 3 zero-training baseline families (`Greedy`, `ElevBest`, `Lyapunov`, `Oracle`) verified against golden analytical numbers.
2. **Phase 2**: Lightweight DRL baseline (`PPO` / `SAC`) trained on the identical frozen `LeoDownlinkEnv` (reusable as the fast onboard policy in Phase 3).
3. **Phase 3**: Enable stochastic Ka-band fading $\zeta(t)$ and onboard computation overhead $E_{\text{ctrl}}(t), \tau_{\text{ctrl}}(t)$ to evaluate LLM-Agent + lightweight model event-triggered collaboration.
