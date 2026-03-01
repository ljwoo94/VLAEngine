"""Configuration loading.

Reads a YAML file and produces a :class:`PolicyConfig` and
:class:`ServerConfig` pair.

Example YAML::

    server:
      host: "0.0.0.0"
      port: 8010

    policy:
      policy_type: echo
      model_path: ""
      device: cpu
      extra:
        action_dim: 10
        action_horizon: 10
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from vlaengine.server import ServerConfig
from vlaengine.types import PolicyConfig


def load_config(path: str | Path) -> tuple[PolicyConfig, ServerConfig]:
    """Load and validate a YAML configuration file.

    Args:
        path: Filesystem path to the YAML file.

    Returns:
        A ``(PolicyConfig, ServerConfig)`` tuple.

    Raises:
        FileNotFoundError: If *path* does not exist.
        KeyError: If required fields are missing.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        raw: dict[str, Any] = yaml.safe_load(f)

    # -- server section -----------------------------------------------------
    srv = raw.get("server", {})
    server_config = ServerConfig(
        host=str(srv.get("host", "0.0.0.0")),
        port=int(srv.get("port", 8010)),
    )

    # -- policy section -----------------------------------------------------
    pol = raw.get("policy", {})
    if "policy_type" not in pol:
        raise KeyError("Config must specify 'policy.policy_type'")

    policy_config = PolicyConfig(
        policy_type=str(pol["policy_type"]),
        model_path=str(pol.get("model_path", "")),
        device=str(pol.get("device", "cuda")),
        extra=dict(pol.get("extra", {})),
    )

    return policy_config, server_config
