"""Tests for XVLAPolicy with mocked model dependencies.

Since the actual X-VLA model (``models.modeling_xvla``) requires heavy
dependencies, these tests mock the model and processor to verify the
policy's integration logic: construction, inference pipeline, device
resolution, and FastAPI endpoint wiring.
"""

from __future__ import annotations

import sys
from types import ModuleType
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from fastapi.testclient import TestClient

torch = pytest.importorskip("torch")

from vlaengine.policy import PolicyRegistry
from vlaengine.server import ServerConfig, create_app
from vlaengine.types import ActionResult, Observation, PolicyConfig


# ---------------------------------------------------------------------------
# Fixtures — mock X-VLA dependencies before importing the policy module
# ---------------------------------------------------------------------------

def _make_mock_modules() -> tuple[MagicMock, MagicMock, MagicMock]:
    """Create mock XVLA model and processor classes/instances."""

    # Mock model
    mock_model_instance = MagicMock()
    mock_model_instance.parameters.return_value = iter(
        [torch.zeros(1, dtype=torch.float32)]
    )
    mock_model_instance.eval.return_value = mock_model_instance
    mock_model_instance.to.return_value = mock_model_instance

    # generate_actions returns (B, T, 10) actions
    mock_model_instance.generate_actions.return_value = torch.randn(1, 10, 10)

    mock_model_cls = MagicMock()
    mock_model_cls.from_pretrained.return_value = mock_model_instance

    # Mock processor
    mock_processor_instance = MagicMock()
    mock_processor_instance.return_value = {
        "input_ids": torch.zeros(1, 50, dtype=torch.long),
        "image_input": torch.zeros(1, 3, 3, 224, 224),
        "image_mask": torch.ones(1, 3, dtype=torch.bool),
    }

    mock_processor_cls = MagicMock()
    mock_processor_cls.from_pretrained.return_value = mock_processor_instance

    return mock_model_cls, mock_processor_cls, mock_model_instance


@pytest.fixture
def _mock_xvla_modules():
    """Inject mock modules for ``models.modeling_xvla`` and
    ``models.processing_xvla`` into ``sys.modules`` so the policy
    can import them without the real package installed.
    """
    mock_model_cls, mock_processor_cls, mock_model_instance = _make_mock_modules()

    # Create fake modules
    models_mod = ModuleType("models")
    modeling_mod = ModuleType("models.modeling_xvla")
    processing_mod = ModuleType("models.processing_xvla")

    modeling_mod.XVLA = mock_model_cls  # type: ignore[attr-defined]
    processing_mod.XVLAProcessor = mock_processor_cls  # type: ignore[attr-defined]

    originals = {}
    for name in ("models", "models.modeling_xvla", "models.processing_xvla"):
        originals[name] = sys.modules.get(name)

    sys.modules["models"] = models_mod
    sys.modules["models.modeling_xvla"] = modeling_mod
    sys.modules["models.processing_xvla"] = processing_mod

    # Also ensure the policy module is re-importable
    policy_mod_name = "vlaengine.policies.xvla"
    if policy_mod_name in sys.modules:
        del sys.modules[policy_mod_name]

    yield {
        "model_cls": mock_model_cls,
        "processor_cls": mock_processor_cls,
        "model_instance": mock_model_instance,
    }

    # Cleanup
    for name, original in originals.items():
        if original is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = original

    sys.modules.pop(policy_mod_name, None)

    # Remove from registry to avoid pollution
    PolicyRegistry._factories.pop("xvla", None)


@pytest.fixture
def xvla_policy(_mock_xvla_modules):
    """Create an XVLAPolicy instance with mocked dependencies."""
    # Force re-registration
    from vlaengine.policies.xvla import XVLAPolicy

    config = PolicyConfig(
        policy_type="xvla",
        model_path="2toINF/X-VLA-Libero",
        device="cpu",
    )
    return XVLAPolicy(config)


@pytest.fixture
def mock_observation() -> Observation:
    """Create a minimal mock observation."""
    return Observation(
        images={
            "image0": np.zeros((256, 256, 3), dtype=np.uint8),
            "image1": np.zeros((256, 256, 3), dtype=np.uint8),
        },
        proprio=np.zeros(20, dtype=np.float32),
        language_instruction="pick up the red block",
        metadata={"domain_id": 3, "steps": 10},
    )


# ---------------------------------------------------------------------------
# Tests — Device Resolution
# ---------------------------------------------------------------------------

class TestDeviceResolution:
    """Test _resolve_device static method."""

    def test_cpu(self, _mock_xvla_modules) -> None:
        import torch
        from vlaengine.policies.xvla import XVLAPolicy

        device = XVLAPolicy._resolve_device("cpu", torch)
        assert device == torch.device("cpu")

    def test_auto_falls_back_to_cpu(self, _mock_xvla_modules) -> None:
        import torch
        from vlaengine.policies.xvla import XVLAPolicy

        with patch.object(torch.cuda, "is_available", return_value=False):
            # Also patch MPS to be unavailable
            mock_backends = MagicMock()
            mock_backends.mps.is_available.return_value = False
            with patch.object(torch, "backends", mock_backends):
                device = XVLAPolicy._resolve_device("auto", torch)
                assert device == torch.device("cpu")

    def test_mps_device(self, _mock_xvla_modules) -> None:
        import torch
        from vlaengine.policies.xvla import XVLAPolicy

        device = XVLAPolicy._resolve_device("mps", torch)
        assert device == torch.device("mps")

    def test_auto_prefers_cuda(self, _mock_xvla_modules) -> None:
        import torch
        from vlaengine.policies.xvla import XVLAPolicy

        with patch.object(torch.cuda, "is_available", return_value=True):
            device = XVLAPolicy._resolve_device("auto", torch)
            assert device == torch.device("cuda")


# ---------------------------------------------------------------------------
# Tests — Policy Construction and Inference
# ---------------------------------------------------------------------------

class TestXVLAPolicy:
    def test_construction(self, xvla_policy, _mock_xvla_modules) -> None:
        """Policy should be created successfully with mocked deps."""
        mocks = _mock_xvla_modules
        mocks["model_cls"].from_pretrained.assert_called_once()
        mocks["processor_cls"].from_pretrained.assert_called_once()
        mocks["model_instance"].eval.assert_called_once()

    def test_get_action_returns_action_result(
        self, xvla_policy, mock_observation
    ) -> None:
        """get_action should return an ActionResult with correct shape."""
        result = xvla_policy.get_action(mock_observation)
        assert isinstance(result, ActionResult)
        assert result.action.ndim == 2
        assert result.action.shape[0] == 10  # T steps
        assert result.action.shape[1] == 10  # action dim

    def test_get_action_info_contains_policy(
        self, xvla_policy, mock_observation
    ) -> None:
        """ActionResult.info should contain policy name and timing."""
        result = xvla_policy.get_action(mock_observation)
        assert result.info["policy"] == "xvla"
        assert "inference_time" in result.info
        assert result.info["inference_time"] >= 0

    def test_reset_is_noop(self, xvla_policy) -> None:
        """reset() should not raise."""
        xvla_policy.reset()

    def test_registry_creation(self, _mock_xvla_modules) -> None:
        """Policy should be creatable via PolicyRegistry."""
        import vlaengine.policies.xvla  # noqa: F401 — trigger registration

        config = PolicyConfig(
            policy_type="xvla",
            model_path="2toINF/X-VLA-Libero",
            device="cpu",
        )
        policy = PolicyRegistry.create(config)
        assert type(policy).__name__ == "XVLAPolicy"


# ---------------------------------------------------------------------------
# Tests — FastAPI Integration
# ---------------------------------------------------------------------------

class TestXVLAServerIntegration:
    """Test the /act endpoint with XVLAPolicy."""

    @pytest.fixture
    def client(self, xvla_policy) -> TestClient:
        app = create_app(xvla_policy, ServerConfig())
        return TestClient(app)

    @staticmethod
    def _make_payload() -> dict:
        return {
            "image0": np.zeros((256, 256, 3), dtype=np.uint8).tolist(),
            "image1": np.zeros((256, 256, 3), dtype=np.uint8).tolist(),
            "proprio": np.zeros(20).tolist(),
            "language_instruction": "pick up the red block",
            "domain_id": 3,
            "steps": 10,
        }

    def test_act_endpoint(self, client: TestClient) -> None:
        resp = client.post("/act", json=self._make_payload())
        assert resp.status_code == 200
        data = resp.json()
        assert "action" in data
        action = np.array(data["action"])
        assert action.ndim == 2
        assert action.shape == (10, 10)

    def test_act_info(self, client: TestClient) -> None:
        resp = client.post("/act", json=self._make_payload())
        info = resp.json()["info"]
        assert info["policy"] == "xvla"

    def test_reset_endpoint(self, client: TestClient) -> None:
        resp = client.post("/reset")
        assert resp.status_code == 200
        assert resp.json() == {"status": "ok"}

    def test_health_endpoint(self, client: TestClient) -> None:
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json() == {"status": "ok"}
