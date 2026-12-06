"""低轨卫星下行链路节能控制器的基础策略接口。"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict

import numpy as np

from envs.env import LeoDownlinkEnv


class BasePolicy(ABC):
    """Unified interface for heuristic, optimization, online control, DRL, and LLM policies."""

    name: str = "BasePolicy"
    is_offline_oracle: bool = False

    def reset(self, obs: np.ndarray, info: Dict[str, Any], env: LeoDownlinkEnv) -> None:
        """Initialize episode-level internal controller states at t = 0."""

    @abstractmethod
    def select_action(self, obs: np.ndarray, info: Dict[str, Any]) -> Dict[str, float]:
        """Return physical control dictionary `{'x': 0|1, 'p': float, 'alpha': 0|1}` for current slot."""
        raise NotImplementedError
