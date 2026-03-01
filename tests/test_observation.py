"""Tests for observation payload parsing."""

from __future__ import annotations

import numpy as np
import pytest

from vlaengine.observation import parse_act_payload
from vlaengine.types import Observation


class TestParseActPayload:
    """Verify that Libero-style payloads are correctly parsed."""

    @staticmethod
    def _make_payload(**overrides) -> dict:
        """Build a minimal valid payload, applying overrides."""
        base = {
            "image0": np.zeros((256, 256, 3), dtype=np.uint8).tolist(),
            "proprio": [1.0, 2.0, 3.0, 4.0, 5.0],
            "language_instruction": "pick up the red cup",
            "domain_id": 3,
            "steps": 10,
        }
        base.update(overrides)
        return base

    def test_basic_parsing(self) -> None:
        payload = self._make_payload()
        obs = parse_act_payload(payload)

        assert isinstance(obs, Observation)
        assert obs.images["image0"].shape == (256, 256, 3)
        assert obs.proprio.shape == (5,)
        assert obs.language_instruction == "pick up the red cup"
        assert obs.metadata["domain_id"] == 3
        assert obs.metadata["steps"] == 10

    def test_multiple_images(self) -> None:
        payload = self._make_payload(
            image1=np.ones((128, 128, 3), dtype=np.uint8).tolist(),
        )
        obs = parse_act_payload(payload)
        assert "image0" in obs.images
        assert "image1" in obs.images
        assert obs.images["image1"].shape == (128, 128, 3)

    def test_numpy_array_passthrough(self) -> None:
        """When images/proprio are already numpy arrays, they pass through."""
        payload = {
            "image0": np.zeros((64, 64, 3), dtype=np.uint8),
            "proprio": np.array([1.0, 2.0]),
            "language_instruction": "test",
        }
        obs = parse_act_payload(payload)
        assert obs.images["image0"].shape == (64, 64, 3)

    def test_missing_images_raises(self) -> None:
        payload = {
            "proprio": [0.0],
            "language_instruction": "test",
        }
        with pytest.raises(ValueError, match="No valid images"):
            parse_act_payload(payload)

    def test_missing_proprio_raises(self) -> None:
        payload = {
            "image0": np.zeros((4, 4, 3), dtype=np.uint8).tolist(),
            "language_instruction": "test",
        }
        with pytest.raises(KeyError, match="proprio"):
            parse_act_payload(payload)

    def test_optional_metadata_absent(self) -> None:
        payload = {
            "image0": np.zeros((4, 4, 3), dtype=np.uint8).tolist(),
            "proprio": [0.0],
            "language_instruction": "test",
        }
        obs = parse_act_payload(payload)
        assert "domain_id" not in obs.metadata
        assert "steps" not in obs.metadata

    def test_language_defaults_to_empty(self) -> None:
        payload = {
            "image0": np.zeros((4, 4, 3), dtype=np.uint8).tolist(),
            "proprio": [0.0],
        }
        obs = parse_act_payload(payload)
        assert obs.language_instruction == ""
