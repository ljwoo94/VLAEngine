"""Policy abstraction layer.

Provides:
- PolicyProtocol: structural interface that any policy must satisfy
- PolicyRegistry: singleton for discovering and instantiating policies
- register_policy: decorator for convenient registration
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Protocol, runtime_checkable

import numpy as np

from vlaengine.types import ActionResult, Observation, ObservationView, PolicyConfig

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Protocol
# ---------------------------------------------------------------------------

@runtime_checkable
class PolicyProtocol(Protocol):
    """Structural interface for all VLA policies.

    Any class that implements ``get_action`` and ``reset`` satisfies
    this protocol — no inheritance required.
    """

    def get_action(self, observation: Observation) -> ActionResult:
        """Compute action(s) given an observation (safe / HTTP path)."""
        ...

    def get_action_view(self, view: ObservationView, out: np.ndarray) -> None:
        """Optional high-frequency path: write actions into *out* in-place.

        Default behaviour falls back to :meth:`get_action`.
        """
        ...

    def reset(self) -> None:
        """Reset any internal state (e.g. action queue, history buffer)."""
        ...


# ---------------------------------------------------------------------------
# Base mixin providing the fallback for get_action_view
# ---------------------------------------------------------------------------

class PolicyBase:
    """Optional convenience base class.

    Policies **may** inherit from this to get a default
    :meth:`get_action_view` that delegates to :meth:`get_action`.
    Inheriting is not required; the :class:`PolicyProtocol` is
    all that matters.
    """

    def get_action_view(self, view: ObservationView, out: np.ndarray) -> None:
        result = self.get_action(view.to_observation())  # type: ignore[attr-defined]
        np.copyto(out[: result.action.shape[0]], result.action)


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

# Type alias for a factory: (PolicyConfig) -> PolicyProtocol
PolicyFactory = Callable[[PolicyConfig], PolicyProtocol]


class PolicyRegistry:
    """Global registry mapping string keys to policy factories.

    Usage::

        @register_policy("echo")
        class EchoPolicy(PolicyBase):
            ...

        policy = PolicyRegistry.create(PolicyConfig(policy_type="echo"))
    """

    _factories: dict[str, PolicyFactory] = {}

    @classmethod
    def register(cls, name: str, factory: PolicyFactory) -> None:
        """Register a factory under *name*.

        Raises:
            ValueError: If *name* is already registered.
        """
        if name in cls._factories:
            raise ValueError(
                f"Policy '{name}' is already registered. "
                f"Existing: {cls._factories[name]}, new: {factory}"
            )
        cls._factories[name] = factory
        logger.info("Registered policy: %s -> %s", name, factory)

    @classmethod
    def create(cls, config: PolicyConfig) -> PolicyProtocol:
        """Instantiate a policy from *config*.

        Raises:
            KeyError: If ``config.policy_type`` is not registered.
        """
        factory = cls._factories.get(config.policy_type)
        if factory is None:
            available = ", ".join(sorted(cls._factories)) or "(none)"
            raise KeyError(
                f"Unknown policy type '{config.policy_type}'. "
                f"Available: {available}"
            )
        policy = factory(config)
        logger.info(
            "Created policy '%s' (type=%s)", config.policy_type, type(policy).__name__
        )
        return policy

    @classmethod
    def available(cls) -> list[str]:
        """Return sorted list of registered policy names."""
        return sorted(cls._factories)

    @classmethod
    def _reset(cls) -> None:
        """Clear all registrations (for testing only)."""
        cls._factories.clear()


# ---------------------------------------------------------------------------
# Decorator
# ---------------------------------------------------------------------------

def register_policy(name: str) -> Callable[[type], type]:
    """Class decorator that registers a policy class under *name*.

    The decorated class must accept a single ``PolicyConfig`` argument
    in its constructor.

    Example::

        @register_policy("my_policy")
        class MyPolicy(PolicyBase):
            def __init__(self, config: PolicyConfig) -> None: ...
            def get_action(self, obs: Observation) -> ActionResult: ...
            def reset(self) -> None: ...
    """

    def _decorator(cls: type) -> type:
        PolicyRegistry.register(name, cls)
        return cls

    return _decorator
