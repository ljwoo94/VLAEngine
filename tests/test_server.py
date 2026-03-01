"""Integration tests for the FastAPI server with EchoPolicy."""

from __future__ import annotations

import numpy as np
import pytest
from fastapi.testclient import TestClient

from vlaengine.policies.echo import EchoPolicy
from vlaengine.server import ServerConfig, create_app
from vlaengine.types import PolicyConfig


@pytest.fixture
def client() -> TestClient:
    """Create a TestClient wired to an EchoPolicy."""
    config = PolicyConfig(
        policy_type="echo",
        device="cpu",
        extra={"action_dim": 10, "action_horizon": 5},
    )
    policy = EchoPolicy(config)
    app = create_app(policy, ServerConfig())
    return TestClient(app)


class TestHealthEndpoint:
    def test_health_ok(self, client: TestClient) -> None:
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json() == {"status": "ok"}


class TestResetEndpoint:
    def test_reset_ok(self, client: TestClient) -> None:
        resp = client.post("/reset")
        assert resp.status_code == 200
        assert resp.json() == {"status": "ok"}


class TestActEndpoint:
    @staticmethod
    def _make_payload(steps: int = 5) -> dict:
        return {
            "image0": np.zeros((64, 64, 3), dtype=np.uint8).tolist(),
            "proprio": [1.0, 2.0, 3.0],
            "language_instruction": "pick up the cup",
            "domain_id": 3,
            "steps": steps,
        }

    def test_act_returns_action(self, client: TestClient) -> None:
        resp = client.post("/act", json=self._make_payload(steps=5))
        assert resp.status_code == 200
        data = resp.json()
        assert "action" in data
        action = np.array(data["action"])
        assert action.shape == (5, 10)
        np.testing.assert_array_equal(action, 0.0)  # echo returns zeros

    def test_act_respects_steps(self, client: TestClient) -> None:
        resp = client.post("/act", json=self._make_payload(steps=3))
        action = np.array(resp.json()["action"])
        assert action.shape == (3, 10)

    def test_act_includes_info(self, client: TestClient) -> None:
        resp = client.post("/act", json=self._make_payload())
        info = resp.json()["info"]
        assert info["policy"] == "echo"
        assert info["language"] == "pick up the cup"

    def test_act_invalid_json(self, client: TestClient) -> None:
        resp = client.post(
            "/act",
            content=b"not json",
            headers={"content-type": "application/json"},
        )
        assert resp.status_code == 400

    def test_act_missing_images(self, client: TestClient) -> None:
        resp = client.post("/act", json={
            "proprio": [1.0],
            "language_instruction": "test",
        })
        assert resp.status_code == 400
        assert "error" in resp.json()

    def test_act_missing_proprio(self, client: TestClient) -> None:
        resp = client.post("/act", json={
            "image0": np.zeros((4, 4, 3), dtype=np.uint8).tolist(),
            "language_instruction": "test",
        })
        assert resp.status_code == 400
