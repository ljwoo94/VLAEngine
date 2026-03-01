"""Tests for core domain types."""

from __future__ import annotations

import numpy as np
import pytest

from vlaengine.types import ActionResult, Observation, ObservationView, PolicyConfig


# ---------------------------------------------------------------------------
# Observation
# ---------------------------------------------------------------------------

class TestObservation:
    def test_creation(self) -> None:
        obs = Observation(
            images={"image0": np.zeros((256, 256, 3), dtype=np.uint8)},
            proprio=np.array([1.0, 2.0, 3.0]),
            language_instruction="pick up the cup",
        )
        assert obs.language_instruction == "pick up the cup"
        assert obs.images["image0"].shape == (256, 256, 3)
        assert obs.proprio.shape == (3,)
        assert obs.metadata == {}

    def test_frozen(self) -> None:
        obs = Observation(
            images={},
            proprio=np.array([0.0]),
            language_instruction="",
        )
        with pytest.raises(AttributeError):
            obs.language_instruction = "new"  # type: ignore[misc]

    def test_metadata(self) -> None:
        obs = Observation(
            images={},
            proprio=np.array([0.0]),
            language_instruction="",
            metadata={"domain_id": 3, "steps": 10},
        )
        assert obs.metadata["domain_id"] == 3
        assert obs.metadata["steps"] == 10


# ---------------------------------------------------------------------------
# ActionResult
# ---------------------------------------------------------------------------

class TestActionResult:
    def test_creation(self) -> None:
        result = ActionResult(
            action=np.zeros((10, 7)),
            info={"policy": "test"},
        )
        assert result.action.shape == (10, 7)
        assert result.info["policy"] == "test"

    def test_frozen(self) -> None:
        result = ActionResult(action=np.zeros((1,)))
        with pytest.raises(AttributeError):
            result.action = np.ones((1,))  # type: ignore[misc]


# ---------------------------------------------------------------------------
# ObservationView
# ---------------------------------------------------------------------------

class TestObservationView:
    def test_pre_allocation(self) -> None:
        view = ObservationView(
            image_shapes={"image0": (256, 256, 3)},
            proprio_dim=10,
        )
        assert view.images["image0"].shape == (256, 256, 3)
        assert view.proprio.shape == (10,)

    def test_update_in_place(self) -> None:
        view = ObservationView(
            image_shapes={"image0": (2, 2, 3)},
            proprio_dim=3,
        )
        img = np.ones((2, 2, 3), dtype=np.uint8) * 42
        proprio = np.array([1.0, 2.0, 3.0], dtype=np.float32)

        view.update(images={"image0": img}, proprio=proprio, language="hello")

        np.testing.assert_array_equal(view.images["image0"], img)
        np.testing.assert_array_equal(view.proprio, proprio)
        assert view.language_instruction == "hello"

    def test_zero_copy_semantics(self) -> None:
        """Verify that update() writes into the same buffer (no reallocation)."""
        view = ObservationView(
            image_shapes={"cam": (2, 2, 1)},
            proprio_dim=2,
        )
        buf_id_before = id(view.images["cam"])
        view.update(
            images={"cam": np.ones((2, 2, 1), dtype=np.uint8)},
            proprio=np.zeros(2, dtype=np.float32),
            language="",
        )
        assert id(view.images["cam"]) == buf_id_before

    def test_to_observation(self) -> None:
        view = ObservationView(
            image_shapes={"image0": (2, 2, 3)},
            proprio_dim=3,
        )
        img = np.ones((2, 2, 3), dtype=np.uint8) * 100
        proprio = np.array([4.0, 5.0, 6.0], dtype=np.float32)
        view.update(images={"image0": img}, proprio=proprio, language="test")

        obs = view.to_observation()
        assert isinstance(obs, Observation)
        assert obs.language_instruction == "test"
        np.testing.assert_array_equal(obs.images["image0"], img)
        # Ensure it's a copy, not a reference
        view.update(
            images={"image0": np.zeros((2, 2, 3), dtype=np.uint8)},
            proprio=np.zeros(3, dtype=np.float32),
            language="changed",
        )
        assert obs.language_instruction == "test"  # snapshot unchanged


# ---------------------------------------------------------------------------
# PolicyConfig
# ---------------------------------------------------------------------------

class TestPolicyConfig:
    def test_defaults(self) -> None:
        cfg = PolicyConfig(policy_type="echo")
        assert cfg.policy_type == "echo"
        assert cfg.model_path == ""
        assert cfg.device == "cuda"
        assert cfg.extra == {}

    def test_frozen(self) -> None:
        cfg = PolicyConfig(policy_type="echo")
        with pytest.raises(AttributeError):
            cfg.policy_type = "other"  # type: ignore[misc]
