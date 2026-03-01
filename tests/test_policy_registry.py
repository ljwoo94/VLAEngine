"""Tests for PolicyRegistry and @register_policy."""

from __future__ import annotations

import pytest

from vlaengine.policy import PolicyBase, PolicyRegistry, register_policy
from vlaengine.types import ActionResult, Observation, PolicyConfig

import numpy as np


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

class _DummyPolicy(PolicyBase):
    def __init__(self, config: PolicyConfig) -> None:
        self.config = config

    def get_action(self, observation: Observation) -> ActionResult:
        return ActionResult(action=np.zeros((1, 1)))

    def reset(self) -> None:
        pass


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestPolicyRegistry:
    def setup_method(self) -> None:
        """Reset registry before each test."""
        PolicyRegistry._reset()

    def test_register_and_create(self) -> None:
        PolicyRegistry.register("dummy", _DummyPolicy)
        cfg = PolicyConfig(policy_type="dummy")
        policy = PolicyRegistry.create(cfg)
        assert isinstance(policy, _DummyPolicy)
        assert policy.config == cfg

    def test_duplicate_register_raises(self) -> None:
        PolicyRegistry.register("dup", _DummyPolicy)
        with pytest.raises(ValueError, match="already registered"):
            PolicyRegistry.register("dup", _DummyPolicy)

    def test_unknown_type_raises(self) -> None:
        with pytest.raises(KeyError, match="Unknown policy type"):
            PolicyRegistry.create(PolicyConfig(policy_type="nonexistent"))

    def test_available(self) -> None:
        PolicyRegistry.register("beta", _DummyPolicy)
        PolicyRegistry.register("alpha", _DummyPolicy.__class__)  # any callable
        assert "beta" in PolicyRegistry.available()

    def test_decorator(self) -> None:
        @register_policy("decorated")
        class DecoratedPolicy(PolicyBase):
            def __init__(self, config: PolicyConfig) -> None:
                pass

            def get_action(self, observation: Observation) -> ActionResult:
                return ActionResult(action=np.zeros((1,)))

            def reset(self) -> None:
                pass

        cfg = PolicyConfig(policy_type="decorated")
        policy = PolicyRegistry.create(cfg)
        assert isinstance(policy, DecoratedPolicy)
