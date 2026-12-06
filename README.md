# LEO Satellite-Ground Downlink Energy-Saving Control (`leo_energy_ctrl`)

Research codebase for **LEO satellite-ground downlink energy-efficient control and LLM/lightweight collaborative decision-making**, strictly built on the **"4 Hard Bones + 7 Core Formulas"** benchmark specification (`../基础模型_精简定稿.md`).

## Directory Structure

```text
leo_energy_ctrl/
├── configs/
│   └── default_config.py        # Immutable dataclass aligned 1-to-1 with Sec. 3 parameters
├── envs/
│   ├── env.py                   # FROZEN Gymnasium-compatible LEO pass environment (Formulas 1–7)
│   └── drl_wrapper.py           # External Phase 2 DRL wrapper (1D dead-zone action, domain rand., shaping)
├── baselines/
│   ├── base.py                  # Unified BasePolicy interface
│   ├── heuristic.py             # Family 1: GreedyPolicy & ElevThresholdPolicy (ElevBest)
│   ├── oracle.py                # Family 2: WaterFillingOraclePolicy (Exact KKT lower bound)
│   ├── lyapunov.py              # Family 3: LyapunovDPPPolicy (Causal online Drift-Plus-Penalty)
│   └── drl_policies.py          # Family 4: SB3DRLPolicy adapter for frozen PPO & SAC checkpoints
├── agents/
│   └── agent_hook.py            # Reserved Phase 3 LLM + lightweight DRL collaborative hook
├── utils/
│   ├── metrics.py               # Episode trajectory recorder & SLA/battery safety evaluator
│   ├── plotting.py              # Phase 1 IEEE verification figure generator
│   └── plotting_phase2.py       # Phase 2 6-method comparison vector PDF figure generator
├── scripts/
│   ├── run_phase1_verify.py     # Phase 1 physical benchmark verification script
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
# 1. Train standard SB3 PPO & SAC with multi-load & sunlight/eclipse battery randomization
$env:OMP_NUM_THREADS="1"; & "D:\Anaconda\envs\deeplearning\python.exe" scripts/train_phase2_drl.py

# 2. Run unified 6-policy evaluation and export vector PDFs
$env:OMP_NUM_THREADS="1"; & "D:\Anaconda\envs\deeplearning\python.exe" scripts/run_phase2_benchmark.py
```
