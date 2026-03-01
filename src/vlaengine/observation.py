"""Observation parsing utilities.

Pure functions that convert raw HTTP payloads (e.g. from the Libero client)
into :class:`Observation` instances.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from vlaengine.types import Observation


def _decode_array(raw: Any) -> np.ndarray:
    """Best-effort decode of a value into a numpy array.

    Supports:
    - Already an ndarray  → pass-through
    - list / nested list  → np.asarray
    - json-numpy encoded  → json_numpy.loads (lazy import)
    - str (file path)     → not supported here (raise)
    """
    if isinstance(raw, np.ndarray):
        return raw
    if isinstance(raw, (list, tuple)):
        return np.asarray(raw)
    if isinstance(raw, str):
        # Try json-numpy first (strings may be json-numpy encoded)
        try:
            import json_numpy
            result = json_numpy.loads(raw)
            if isinstance(result, np.ndarray):
                return result
            return np.asarray(result)
        except Exception:
            raise ValueError(
                f"Cannot decode string to array. "
                f"Expected json-numpy encoded data, got: {raw[:80]!r}..."
            )
    raise TypeError(f"Unsupported array type: {type(raw)}")


def _decode_image(raw: Any) -> np.ndarray:
    """Decode an image from various representations.

    Returns an array of shape (H, W, C) with dtype uint8.
    """
    arr = _decode_array(raw)
    # Handle encoded bytes (1-D array) – decode with cv2 if available
    if arr.ndim == 1:
        try:
            import cv2
            decoded = cv2.imdecode(arr.astype(np.uint8), cv2.IMREAD_COLOR)
            if decoded is not None:
                return decoded
        except ImportError:
            pass
        raise ValueError("Received 1-D image data but cv2 is not available for decoding.")
    return arr.astype(np.uint8) if arr.dtype != np.uint8 else arr


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

_IMAGE_KEYS = ("image0", "image1", "image2")


def parse_act_payload(payload: dict[str, Any]) -> Observation:
    """Convert a Libero-style ``/act`` JSON payload into an :class:`Observation`.

    Expected payload keys (matching ``libero_client.py``):
    - ``image0``, ``image1`` (optional ``image2``): camera images
    - ``proprio``: proprioceptive state (json-numpy encoded)
    - ``language_instruction``: task description string
    - ``domain_id`` (optional): integer domain identifier
    - ``steps`` (optional): number of action steps to predict

    Returns:
        A frozen :class:`Observation` instance.

    Raises:
        ValueError: If no images are found in the payload.
        KeyError: If required fields are missing.
    """
    # -- images -------------------------------------------------------------
    images: dict[str, np.ndarray] = {}
    for key in _IMAGE_KEYS:
        if key in payload:
            images[key] = _decode_image(payload[key])

    if not images:
        raise ValueError(
            "No valid images found in payload. "
            f"Expected at least one of: {_IMAGE_KEYS}"
        )

    # -- proprio ------------------------------------------------------------
    if "proprio" not in payload:
        raise KeyError("Missing required field: 'proprio'")
    proprio = _decode_array(payload["proprio"]).astype(np.float32)

    # -- language -----------------------------------------------------------
    language = str(payload.get("language_instruction", ""))

    # -- metadata (optional fields) -----------------------------------------
    metadata: dict[str, Any] = {}
    if "domain_id" in payload:
        metadata["domain_id"] = int(payload["domain_id"])
    if "steps" in payload:
        metadata["steps"] = int(payload["steps"])

    return Observation(
        images=images,
        proprio=proprio,
        language_instruction=language,
        metadata=metadata,
    )
