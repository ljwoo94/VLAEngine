"""Echo policy — returns dummy actions for pipeline testing.

The echo policy generates zero-filled actions whose shape mirrors
what the Libero client expects (T steps × 10 action dims).
It is useful for verifying the server-client pipeline end-to-end
without loading any real model weights.
"""

from __future__ import annotations

import numpy as np

from vlaengine.policy import PolicyBase, register_policy
from vlaengine.types import ActionResult, Observation, ObservationView, PolicyConfig


@register_policy("echo")
class EchoPolicy(PolicyBase):
    """Dummy policy for testing.  Returns zeros shaped like real actions."""

    def __init__(self, config: PolicyConfig) -> None:
        self._action_dim: int = int(config.extra.get("action_dim", 10))
        self._action_horizon: int = int(config.extra.get("action_horizon", 10))

    def get_action(self, observation: Observation) -> ActionResult:
        steps = observation.metadata.get("steps", self._action_horizon)
        action = np.zeros((steps, self._action_dim), dtype=np.float32)
        return ActionResult(
            action=action,
            info={"policy": "echo", "language": observation.language_instruction},
        )

    def get_action_view(self, view: ObservationView, out: np.ndarray) -> None:
        """Zero-fill the output buffer directly (no allocation)."""
        out[:] = 0.0

    def reset(self) -> None:
        pass  # stateless
