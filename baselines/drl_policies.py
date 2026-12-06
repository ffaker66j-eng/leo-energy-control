"""
Family 4: Lightweight Deep Reinforcement Learning Policies (`PPO` and `SAC` via SB3).

Wraps frozen Stable-Baselines3 checkpoints into the unified `BasePolicy` interface so
`PPO` and `SAC` are evaluated directly on the raw `LeoDownlinkEnv` under 100% identical
physical metrics alongside `Greedy`, `ElevBest`, `Lyapunov`, and `Oracle` — and can also
serve directly as the lightweight onboard executor (`light_agent`) in Phase 3.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Union

import numpy as np

from baselines.base import BasePolicy
from configs.default_config import EnvConfig
from envs.drl_wrapper import (
    DEAD_ZONE_THRESHOLD,
    P_MIN_EFF_W,
    build_drl_obs,
    compute_rem_det_cap_bits,
    decode_deadzone_action,
)
from envs.env import LeoDownlinkEnv


class SB3DRLPolicy(BasePolicy):
    """Unified evaluation policy adapter for frozen Stable-Baselines3 PPO / SAC models."""

    def __init__(
        self,
        algo: str,
        model_or_path: Union[str, Path, Any],
        *,
        name: str | None = None,
        dead_zone: float = DEAD_ZONE_THRESHOLD,
        p_min_eff_w: float = P_MIN_EFF_W,
        device: str = "cpu",
    ):
        algo_upper = algo.upper()
        if algo_upper not in ("PPO", "SAC"):
            raise ValueError(f"Unsupported SB3 algorithm '{algo}'. Expected 'PPO' or 'SAC'.")

        self.algo = algo_upper
        self.name = name if name is not None else algo_upper
        self.dead_zone = dead_zone
        self.p_min_eff_w = p_min_eff_w

        if isinstance(model_or_path, (str, Path)):
            from stable_baselines3 import PPO, SAC

            cls = PPO if self.algo == "PPO" else SAC
            self.model = cls.load(str(model_or_path), device=device)
        else:
            self.model = model_or_path

        self._cfg: EnvConfig = EnvConfig()
        self._max_cap_bits: float = 1.0
        self._rem_det_cap_bits: np.ndarray = np.zeros(1, dtype=np.float64)

    def reset(self, obs: np.ndarray, info: Dict[str, Any], env: LeoDownlinkEnv) -> None:
        self._cfg = env.cfg
        self._max_cap_bits = env.max_pass_capacity_bits
        self._rem_det_cap_bits = compute_rem_det_cap_bits(env.get_static_pass_spec())

    def select_action(self, obs: np.ndarray, info: Dict[str, Any]) -> Dict[str, float]:
        drl_obs = build_drl_obs(
            obs,
            info,
            self._cfg,
            self._max_cap_bits,
            self._rem_det_cap_bits,
        )
        act_arr, _ = self.model.predict(drl_obs, deterministic=True)
        scalar_a = float(np.asarray(act_arr, dtype=np.float64).reshape(-1)[0])
        x_cmd, p_cmd = decode_deadzone_action(
            scalar_a,
            self._cfg.p_max_w,
            q_bits=float(info["q_bits"]),
            dead_zone=self.dead_zone,
            p_min_eff_w=self.p_min_eff_w,
        )
        return {"x": x_cmd, "p": p_cmd, "alpha": 0}
