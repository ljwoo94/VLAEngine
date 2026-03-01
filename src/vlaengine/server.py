"""FastAPI server factory.

Keeps the HTTP layer completely separate from any specific policy
implementation.  Call :func:`create_app` with a policy that satisfies
:class:`PolicyProtocol` to get a ready-to-run FastAPI application.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from vlaengine.observation import parse_act_payload
from vlaengine.policy import PolicyProtocol

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ServerConfig:
    """Immutable server configuration."""

    host: str = "0.0.0.0"
    port: int = 8010


def create_app(policy: PolicyProtocol, config: ServerConfig | None = None) -> FastAPI:
    """Build a FastAPI application wired to *policy*.

    Args:
        policy: Any object satisfying :class:`PolicyProtocol`.
        config: Optional server configuration (used only for metadata).

    Returns:
        A configured :class:`FastAPI` instance.
    """
    cfg = config or ServerConfig()

    app = FastAPI(
        title="VLAEngine Inference Server",
        version="0.1.0",
        description="Modular VLA inference framework",
    )

    # -- /health ------------------------------------------------------------

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    # -- /act ---------------------------------------------------------------

    @app.post("/act")
    async def act(request: Request) -> JSONResponse:
        """Libero-compatible action inference endpoint.

        Expects a JSON payload with images, proprio, and language_instruction.
        Returns predicted actions as a JSON array.
        """
        try:
            payload: dict[str, Any] = await request.json()
        except Exception as e:
            logger.error("Failed to parse JSON body: %s", e)
            return JSONResponse(
                {"error": "Invalid JSON body"}, status_code=400
            )

        try:
            observation = parse_act_payload(payload)
        except (ValueError, KeyError, TypeError) as e:
            logger.error("Payload parsing failed: %s", e)
            return JSONResponse(
                {"error": f"Payload parsing error: {e}"}, status_code=400
            )

        try:
            t0 = time.perf_counter()
            result = policy.get_action(observation)
            dt = time.perf_counter() - t0
            logger.debug("Inference took %.4fs", dt)
        except Exception as e:
            logger.exception("Inference failed")
            return JSONResponse(
                {"error": f"Inference error: {e}"}, status_code=500
            )

        return JSONResponse({
            "action": result.action.tolist(),
            "info": result.info,
        })

    # -- /reset -------------------------------------------------------------

    @app.post("/reset")
    async def reset() -> dict[str, str]:
        """Reset the policy's internal state."""
        try:
            policy.reset()
            return {"status": "ok"}
        except Exception as e:
            logger.exception("Reset failed")
            return JSONResponse(
                {"error": f"Reset failed: {e}"}, status_code=500
            )

    return app
