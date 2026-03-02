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
    # 2b. Lazy-load policy module if not yet registered
    # ------------------------------------------------------------------
    from vlaengine.policy import PolicyRegistry

    if policy_config.policy_type not in PolicyRegistry.available():
        import importlib

        mod_name = f"vlaengine.policies.{policy_config.policy_type}"
        try:
            importlib.import_module(mod_name)
            logger.info("Lazy-loaded policy module: %s", mod_name)
        except ImportError as e:
            logger.warning(
                "Could not lazy-load policy '%s': %s",
                policy_config.policy_type,
                e,
            )

    # ------------------------------------------------------------------
    # 3. Create policy via registry
    # ------------------------------------------------------------------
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
