"""VLAEngine CLI entry point.

Usage::

    uv run python main.py --config configs/echo.yaml
"""

from __future__ import annotations

import argparse
import logging

import uvicorn


def cli() -> None:
    parser = argparse.ArgumentParser(
        description="VLAEngine — Modular VLA Inference Server"
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to YAML configuration file",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity (default: INFO)",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    logger = logging.getLogger("vlaengine")

    # ------------------------------------------------------------------
    # 1. Load config
    # ------------------------------------------------------------------
    from vlaengine.config import load_config

    policy_config, server_config = load_config(args.config)
    logger.info("Policy config: %s", policy_config)
    logger.info("Server config: %s", server_config)

    # ------------------------------------------------------------------
    # 2. Ensure built-in policies are registered
    # ------------------------------------------------------------------
    import vlaengine.policies  # noqa: F401 — triggers auto-registration

    # ------------------------------------------------------------------
    # 3. Create policy via registry
    # ------------------------------------------------------------------
    from vlaengine.policy import PolicyRegistry

    policy = PolicyRegistry.create(policy_config)
    logger.info("Available policies: %s", PolicyRegistry.available())

    # ------------------------------------------------------------------
    # 4. Build FastAPI app & launch
    # ------------------------------------------------------------------
    from vlaengine.server import create_app

    app = create_app(policy, server_config)
    logger.info(
        "🚀 Starting VLAEngine server at http://%s:%d",
        server_config.host,
        server_config.port,
    )
    uvicorn.run(app, host=server_config.host, port=server_config.port)


if __name__ == "__main__":
    cli()
