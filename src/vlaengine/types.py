"""Core domain types for VLAEngine.

Defines the data contracts used throughout the framework:
- Observation / ActionResult: frozen dataclasses for the safe HTTP path
- ObservationView: pre-allocated mutable view for 100Hz in-process loops
- PolicyConfig: immutable configuration for policy instantiation
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


# ---------------------------------------------------------------------------
# Safe path (HTTP API, ~30 Hz): frozen, immutable data objects
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Observation:
    """Immutable observation snapshot sent from a client.

    All fields are read-only after construction.  numpy arrays are
    referenced (not deep-copied), so the caller must not mutate them
    after handing them to an Observation.
    """

    images: dict[str, np.ndarray]
    """Camera images keyed by name, e.g. {"image0": (H, W, 3)}."""

    proprio: np.ndarray
    """Proprioceptive state vector."""

    language_instruction: str
    """Natural-language task description."""

    metadata: dict[str, Any] = field(default_factory=dict)
    """Optional extra fields (domain_id, steps, etc.)."""


@dataclass(frozen=True)
class ActionResult:
    """Immutable result returned by a policy."""

    action: np.ndarray
    """Predicted actions, shape (T, action_dim)."""

    info: dict[str, Any] = field(default_factory=dict)
    """Auxiliary diagnostics (timing, confidence, etc.)."""


# ---------------------------------------------------------------------------
# Fast path (100 Hz in-process loop): zero-alloc mutable view
# ---------------------------------------------------------------------------

class ObservationView:
    """Zero-copy mutable view over pre-allocated buffers.

    Use this in tight control loops where per-frame dataclass allocation
    is undesirable.  Call :meth:`update` each tick to copy sensor data
    into the pre-allocated numpy buffers *in-place*.

    Example::

        view = ObservationView(
            image_shapes={"image0": (256, 256, 3)},
            proprio_dim=20,
        )
        for frame in sensor_stream:
            view.update(images=frame.images, proprio=frame.proprio,
                        language="pick up the cup")
            policy.get_action_view(view, out=action_buffer)
    """

    __slots__ = ("_images", "_proprio", "_language", "_metadata")

    def __init__(
        self,
        image_shapes: dict[str, tuple[int, ...]],
        proprio_dim: int,
    ) -> None:
        self._images: dict[str, np.ndarray] = {
            k: np.empty(shape, dtype=np.uint8) for k, shape in image_shapes.items()
        }
        self._proprio: np.ndarray = np.empty(proprio_dim, dtype=np.float32)
        self._language: str = ""
        self._metadata: dict[str, Any] = {}

    # -- accessors (read-only properties) -----------------------------------

    @property
    def images(self) -> dict[str, np.ndarray]:
        return self._images

    @property
    def proprio(self) -> np.ndarray:
        return self._proprio

    @property
    def language_instruction(self) -> str:
        return self._language

    @property
    def metadata(self) -> dict[str, Any]:
        return self._metadata

    # -- mutators -----------------------------------------------------------

    def update(
        self,
        images: dict[str, np.ndarray],
        proprio: np.ndarray,
        language: str,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Copy sensor data into pre-allocated buffers (no heap allocation)."""
        for k, img in images.items():
            np.copyto(self._images[k], img)
        np.copyto(self._proprio, proprio)
        self._language = language
        if metadata:
            self._metadata.update(metadata)

    def to_observation(self) -> Observation:
        """Snapshot current state into a frozen :class:`Observation`."""
        return Observation(
            images={k: v.copy() for k, v in self._images.items()},
            proprio=self._proprio.copy(),
            language_instruction=self._language,
            metadata=self._metadata.copy(),
        )


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PolicyConfig:
    """Immutable configuration consumed by :class:`PolicyRegistry`."""

    policy_type: str
    """Registry key, e.g. 'echo', 'xvla', 'groot'."""

    model_path: str = ""
    """Path to pretrained model / checkpoint directory."""

    device: str = "cuda"
    """Target device string ('cuda', 'cpu', 'auto')."""

    extra: dict[str, Any] = field(default_factory=dict)
    """Arbitrary additional kwargs forwarded to the policy constructor."""
