"""VLAEngine: Modular VLA Inference Framework.

A framework for experimenting with various VLA (Vision-Language-Action) models
through a unified FastAPI server-client architecture.
"""

from vlaengine.types import ActionResult, Observation, ObservationView, PolicyConfig
from vlaengine.policy import PolicyProtocol, PolicyRegistry, register_policy

__all__ = [
    "ActionResult",
    "Observation",
    "ObservationView",
    "PolicyConfig",
    "PolicyProtocol",
    "PolicyRegistry",
    "register_policy",
]
