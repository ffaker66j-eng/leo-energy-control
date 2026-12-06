"""
Reserved interface hook for Phase 2 (lightweight DRL) & Phase 3 (LLM + lightweight collaboration).

Designed around Formula 4 of `基础模型_精简定稿.md`:
    E_ctrl(t) = alpha(t) * E_heavy + (1 - alpha(t)) * E_light
    dt_tx(t)  = dt - [alpha(t) * tau_heavy + (1 - alpha(t)) * tau_light]
"""

from __future__ import annotations

from typing import Any, Dict, Protocol

import numpy as np


class ControllerBackend(Protocol):
    """Protocol implemented by both lightweight policies and LLM-based planners."""

    def reset(self, obs: np.ndarray, info: Dict[str, Any]) -> None:
        ...

    def act(self, obs: np.ndarray, info: Dict[str, Any]) -> Dict[str, float]:
        ...


class CollaborativeAgentHook:
    """
    Event-triggered / uncertainty-triggered coordinator shell between:
      - `light_agent` (alpha(t) = 0: lightweight DRL or analytical policy, E_light = 0.025 J, tau_light = 0 s)
      - `heavy_agent` (alpha(t) = 1: LLM strategic planner, E_heavy = 30 J, tau_heavy = 1.5 s)

    Kept dormant in Phase 1 (`enable_ctrl_cost = False`); ready for plug-and-play activation in Phase 3.
    """

    def __init__(self, light_agent: Any, heavy_agent: Any = None, trigger_fn: Any = None):
        self.light_agent = light_agent
        self.heavy_agent = heavy_agent
        self.trigger_fn = trigger_fn

    def reset(self, obs: np.ndarray, info: Dict[str, Any]) -> None:
        if hasattr(self.light_agent, "reset"):
            self.light_agent.reset(obs, info)
        if self.heavy_agent is not None and hasattr(self.heavy_agent, "reset"):
            self.heavy_agent.reset(obs, info)

    def select_action(self, obs: np.ndarray, info: Dict[str, Any]) -> Dict[str, float]:
        use_heavy = bool(self.trigger_fn(obs, info)) if (self.heavy_agent and self.trigger_fn) else False
        if use_heavy:
            act = self.heavy_agent.select_action(obs, info)
            act["alpha"] = 1
            return act
        act = self.light_agent.select_action(obs, info)
        act["alpha"] = 0
        return act
