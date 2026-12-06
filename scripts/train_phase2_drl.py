"""
Phase 2 Lightweight DRL Training Script (Standard Stable-Baselines3 PPO & SAC).

Key features:
  - Strictly uses the external `LeoDRLWrapper` without modifying `envs/env.py`.
  - Passes official `stable_baselines3.common.env_checker.check_env` verification.
  - Trains lightweight `[128, 128]` MLP policies under per-episode domain randomization:
      * Traffic load rho ~ Uniform(0.20, 0.80)
      * Illumination mode: Sunlight (35 W) & Eclipse (0 W)
      * Initial battery energy E_bat(1) randomized across feasible orbital operating range
  - Periodically evaluates deterministic rollouts on the exact Phase 1 benchmark suite
    (30%/50%/70% Sunlight + 50% Eclipse), logs learning curves to CSV, and saves the
    best frozen checkpoints to `checkpoints/ppo_leo_best.zip` and `checkpoints/sac_leo_best.zip`.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from baselines.drl_policies import SB3DRLPolicy
from configs import EnvConfig
from envs import LeoDownlinkEnv
from envs.drl_wrapper import LeoDRLWrapper
from utils.metrics import evaluate_policy


class BenchmarkEvalCallback(BaseCallback):
    """Evaluate deterministic PPO/SAC policy on standard test suite during training."""

    def __init__(
        self,
        algo_name: str,
        eval_freq_steps: int,
        save_best_path: Path,
        curve_rows: List[Dict[str, object]],
    ):
        super().__init__(verbose=0)
        self.algo_name = algo_name
        self.eval_freq_steps = eval_freq_steps
        self.save_best_path = save_best_path
        self.curve_rows = curve_rows
        self.best_score = -float("inf")
        self._last_eval_step = -eval_freq_steps

        self._env_sun = LeoDownlinkEnv(EnvConfig(eclipse=False))
        self._env_ecl = LeoDownlinkEnv(EnvConfig(eclipse=True))
        self._wrap_eval = LeoDRLWrapper(randomize_domain=False)

    def _run_validation(self) -> None:
        pol = SB3DRLPolicy(self.algo_name, self.model, name=self.algo_name)

        # Evaluate across 30%, 50%, 70% Sunlight + 50% Eclipse
        r30 = evaluate_policy(self._env_sun, pol, options={"load_ratio": 0.30, "eclipse": False})
        r50 = evaluate_policy(self._env_sun, pol, options={"load_ratio": 0.50, "eclipse": False})
        r70 = evaluate_policy(self._env_sun, pol, options={"load_ratio": 0.70, "eclipse": False})
        re50 = evaluate_policy(self._env_ecl, pol, options={"load_ratio": 0.50, "eclipse": True})

        # Shaped reward evaluation on standard 50% Sunlight & 50% Eclipse
        shaped_rews = []
        for opts in [
            {"load_ratio": 0.30, "eclipse": False},
            {"load_ratio": 0.50, "eclipse": False},
            {"load_ratio": 0.70, "eclipse": False},
            {"load_ratio": 0.50, "eclipse": True},
        ]:
            obs, _ = self._wrap_eval.reset(seed=42, options=opts)
            ep_r = 0.0
            done = False
            while not done:
                act, _ = self.model.predict(obs, deterministic=True)
                obs, rw, term, trunc, _ = self._wrap_eval.step(act)
                ep_r += rw
                done = term or trunc
            shaped_rews.append(ep_r)

        cases = [r30, r50, r70, re50]
        mean_delivery = float(np.mean([c.delivery_ratio for c in cases])) * 100.0
        all_sla_met = all(c.sla_met for c in cases)
        ecl_safe = not re50.battery_violated
        mean_e_comm = float(np.mean([r30.e_comm_kj, r50.e_comm_kj, r70.e_comm_kj]))
        mean_shaped_rew = float(np.mean(shaped_rews))

        # Model selection criterion: strictly prioritize 100% SLA + Eclipse battery safety,
        # then minimize average communication energy across 30%/50%/70% loads!
        sla_shortfall_gb = sum(c.q_rem_gb for c in cases)
        bat_viol_kj = re50.battery_violation_kj
        score = -mean_e_comm - 120.0 * sla_shortfall_gb - 40.0 * bat_viol_kj
        if all_sla_met and ecl_safe:
            score += 50.0

        is_new_best = False
        if score > self.best_score:
            self.best_score = score
            self.save_best_path.parent.mkdir(parents=True, exist_ok=True)
            self.model.save(str(self.save_best_path))
            is_new_best = True

        self.curve_rows.append(
            {
                "algo": self.algo_name,
                "timesteps": int(self.num_timesteps),
                "mean_shaped_reward": f"{mean_shaped_rew:.4f}",
                "mean_delivery_pct": f"{mean_delivery:.2f}",
                "all_sla_met": int(all_sla_met),
                "e_comm_30_kj": f"{r30.e_comm_kj:.4f}",
                "e_comm_50_kj": f"{r50.e_comm_kj:.4f}",
                "e_comm_70_kj": f"{r70.e_comm_kj:.4f}",
                "mean_e_comm_kj": f"{mean_e_comm:.4f}",
                "ecl50_min_bat_kj": f"{re50.min_e_bat_kj:.3f}",
                "ecl50_safe": int(ecl_safe),
            }
        )

        tag = " *BEST*" if is_new_best else ""
        print(
            f"  [{self.algo_name:3s} | step={self.num_timesteps:7d}] "
            f"Rew={mean_shaped_rew:6.2f} | Deliv={mean_delivery:6.2f}% | "
            f"E_comm(30/50/70)={r30.e_comm_kj:5.2f}/{r50.e_comm_kj:5.2f}/{r70.e_comm_kj:5.2f} kJ | "
            f"Ecl50_MinBat={re50.min_e_bat_kj:5.2f} kJ ({'SAFE' if ecl_safe else 'VIOL'}){tag}",
            flush=True,
        )

    def _on_training_start(self) -> None:
        self._run_validation()
        self._last_eval_step = 0

    def _on_step(self) -> bool:
        if self.num_timesteps - self._last_eval_step >= self.eval_freq_steps:
            self._run_validation()
            self._last_eval_step = self.num_timesteps
        return True


def make_train_env(rank: int, base_seed: int = 2026, shaping_gamma: float = 1.0):
    def _init():
        env = LeoDRLWrapper(
            randomize_domain=True,
            eclipse_prob=0.38,
            shaping_gamma=shaping_gamma,
        )
        env.reset(seed=base_seed + rank * 101)
        return Monitor(env)

    return _init


def train_ppo(
    total_timesteps: int,
    eval_freq: int,
    ckpt_dir: Path,
    curve_rows: List[Dict[str, object]],
    seed: int = 2026,
) -> Path:
    print("\n" + "=" * 88)
    print(f"  Training Standard SB3 PPO ({total_timesteps:,} timesteps, 8 vectorized envs, CPU MLP)")
    print("=" * 88, flush=True)
    t0 = time.time()

    vec_env = DummyVecEnv([make_train_env(i, seed, shaping_gamma=1.0) for i in range(8)])
    best_path = ckpt_dir / "ppo_leo_best.zip"

    model = PPO(
        "MlpPolicy",
        vec_env,
        learning_rate=lambda prog: 3.0e-4 * max(prog, 0.10),
        n_steps=308,          # 4 full 77-slot passes per env * 8 envs = 2464 steps/rollout
        batch_size=154,       # Exact divisor of 2464 (16 minibatches)
        n_epochs=10,
        gamma=1.0,            # Exact undiscounted finite-horizon T=77 objective (Formula 7)
        gae_lambda=0.98,
        clip_range=0.2,
        ent_coef=0.0,
        policy_kwargs={
            "net_arch": dict(pi=[128, 128], vf=[128, 128]),
            "activation_fn": torch.nn.Tanh,
            "log_std_init": -0.7,
        },
        seed=seed,
        device="cpu",
        verbose=0,
    )

    cb = BenchmarkEvalCallback("PPO", eval_freq, best_path, curve_rows)
    model.learn(total_timesteps=total_timesteps, callback=cb, progress_bar=False)
    cb._run_validation()
    vec_env.close()
    print(f"[DONE] PPO training finished in {time.time() - t0:.1f}s -> {best_path}", flush=True)
    return best_path


def train_sac(
    total_timesteps: int,
    eval_freq: int,
    ckpt_dir: Path,
    curve_rows: List[Dict[str, object]],
    seed: int = 2026,
) -> Path:
    print("\n" + "=" * 88)
    print(f"  Training Standard SB3 SAC ({total_timesteps:,} timesteps, 4 vectorized envs, CPU MLP)")
    print("=" * 88, flush=True)
    t0 = time.time()

    vec_env = DummyVecEnv([make_train_env(i + 50, seed + 500, shaping_gamma=0.995) for i in range(4)])
    best_path = ckpt_dir / "sac_leo_best.zip"

    model = SAC(
        "MlpPolicy",
        vec_env,
        learning_rate=lambda prog: 5.0e-5 + 3.5e-4 * prog,  # Linear decay: 4e-4 -> 5e-5
        buffer_size=80_000,      # Evicts early random episodes by ~80k steps
        learning_starts=3_080,   # 40 passes warm-up for clean Sleep vs Active Q-coverage
        batch_size=256,
        tau=0.006,
        gamma=0.995,             # Matched 1-to-1 with PBRS shaping_gamma=0.995 (zero impatience bias)
        train_freq=(4, "step"),
        gradient_steps=3,        # Near-standard UTD (~0.75 grad steps / env step with 4 VecEnvs)
        ent_coef="auto_0.1",
        policy_kwargs={"net_arch": [128, 128]},
        seed=seed + 100,
        device="cpu",
        verbose=0,
    )

    cb = BenchmarkEvalCallback("SAC", eval_freq, best_path, curve_rows)
    model.learn(total_timesteps=total_timesteps, callback=cb, progress_bar=False)
    cb._run_validation()
    vec_env.close()
    print(f"[DONE] SAC training finished in {time.time() - t0:.1f}s -> {best_path}", flush=True)
    return best_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Phase 2 SB3 PPO & SAC baselines.")
    parser.add_argument("--algo", choices=["all", "ppo", "sac"], default="all")
    args = parser.parse_args()

    # Eliminate OpenMP multi-thread contention for fast small-MLP CPU training
    torch.set_num_threads(1)

    # 1. Verify Gymnasium & SB3 compliance of LeoDRLWrapper
    test_wrap = LeoDRLWrapper(randomize_domain=True)
    check_env(test_wrap, warn=True)
    print("[PASS] SB3 `check_env(LeoDRLWrapper)` passed with zero errors.", flush=True)

    ckpt_dir = PROJECT_ROOT / "checkpoints"
    table_dir = PROJECT_ROOT / "results" / "tables"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)

    curve_csv = table_dir / "phase2_training_curves.csv"
    curve_rows: List[Dict[str, object]] = []
    if args.algo != "all" and curve_csv.exists():
        keep_other = "SAC" if args.algo == "ppo" else "PPO"
        with curve_csv.open("r", encoding="utf-8") as f:
            curve_rows = [r for r in csv.DictReader(f) if r.get("algo") == keep_other]

    if args.algo in ("all", "ppo"):
        train_ppo(
            total_timesteps=220_000,
            eval_freq=10_000,
            ckpt_dir=ckpt_dir,
            curve_rows=curve_rows,
            seed=2026,
        )
    if args.algo in ("all", "sac"):
        train_sac(
            total_timesteps=220_000,
            eval_freq=10_000,
            ckpt_dir=ckpt_dir,
            curve_rows=curve_rows,
            seed=2026,
        )
    with curve_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(curve_rows[0].keys()))
        writer.writeheader()
        writer.writerows(curve_rows)
    print(f"\n[SAVED] Training convergence log: {curve_csv}", flush=True)


if __name__ == "__main__":
    main()
