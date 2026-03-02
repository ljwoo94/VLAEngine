"""X-VLA policy adapter.

Wraps the X-VLA model (``PreTrainedModel`` subclass) behind
:class:`PolicyProtocol`.  The model is loaded via HuggingFace-compatible
``from_pretrained()``, which accepts either a Hub model ID
(e.g. ``2toINF/X-VLA-Libero``) or a local directory containing
safetensors + config.

To use::

    # In config.yaml:
    policy:
      policy_type: xvla
      model_path: "2toINF/X-VLA-Libero"   # or local path
      device: mps                          # cuda / mps / cpu / auto
      extra:
        processor_path: ""                 # defaults to model_path
        lora_path: ""                      # optional LoRA adapter
"""

from __future__ import annotations

import logging
import time
from typing import Any

import numpy as np

from vlaengine.policy import PolicyBase, register_policy
from vlaengine.types import ActionResult, Observation, PolicyConfig

logger = logging.getLogger(__name__)


@register_policy("xvla")
class XVLAPolicy(PolicyBase):
    """Adapter bridging the X-VLA model to :class:`PolicyProtocol`.

    Construction loads the pretrained model and optional LoRA weights.
    Each :meth:`get_action` call runs the processor → model pipeline
    and returns an :class:`ActionResult`.
    """

    def __init__(self, config: PolicyConfig) -> None:
        try:
            import torch
            from models.modeling_xvla import XVLA
            from models.processing_xvla import XVLAProcessor
        except ImportError as e:
            raise ImportError(
                "X-VLA dependencies not found. Install the xvla package and "
                "ensure 'models.modeling_xvla' is on your PYTHONPATH."
            ) from e

        self._device = self._resolve_device(config.device, torch)

        # Load processor
        processor_path = config.extra.get("processor_path") or config.model_path
        logger.info("Loading XVLAProcessor from %s", processor_path)
        self._processor = XVLAProcessor.from_pretrained(processor_path)

        # Load model
        logger.info("Loading XVLA model from %s", config.model_path)
        self._model = (
            XVLA.from_pretrained(
                config.model_path,
                trust_remote_code=True,
                torch_dtype=torch.float32,
            )
            .to(self._device)
            .to(torch.float32)
        )

        # Optional LoRA
        lora_path = config.extra.get("lora_path")
        if lora_path:
            from peft import PeftModel
            logger.info("Applying LoRA weights from %s", lora_path)
            self._model = PeftModel.from_pretrained(
                self._model, lora_path, torch_dtype=torch.float32
            ).to(self._device)

        self._model.eval()
        self._torch = torch
        logger.info("XVLAPolicy ready on %s", self._device)

    @staticmethod
    def _resolve_device(device_str: str, torch: Any) -> Any:
        """Resolve device string to a torch.device.

        Supports 'cuda', 'mps' (Apple Silicon), 'cpu', and 'auto'.
        With 'auto', selects the best available accelerator:
        cuda → mps → cpu.
        """
        if device_str == "auto":
            if torch.cuda.is_available():
                return torch.device("cuda")
            if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                return torch.device("mps")
            return torch.device("cpu")
        if device_str == "mps":
            return torch.device("mps")
        return torch.device(device_str)

    def get_action(self, observation: Observation) -> ActionResult:
        """Run X-VLA inference on an observation.

        Pipeline:
        1. Convert images to PIL and run through processor
        2. Build proprio / domain_id tensors
        3. Call model.generate_actions()
        4. Return ActionResult
        """
        from PIL import Image

        torch = self._torch

        # Decode images → PIL
        images = [Image.fromarray(img) for img in observation.images.values()]

        # Processor
        inputs = self._processor(images, observation.language_instruction)

        # Proprio & domain_id
        proprio = torch.as_tensor(observation.proprio, dtype=torch.float32)
        domain_id = torch.tensor(
            [observation.metadata.get("domain_id", 0)], dtype=torch.long
        )

        # Move to device
        device = self._device
        dtype = next(self._model.parameters()).dtype

        def _to_model(t: Any) -> Any:
            if not isinstance(t, torch.Tensor):
                t = torch.as_tensor(t)
            return (
                t.to(device=device, dtype=dtype)
                if t.is_floating_point()
                else t.to(device=device)
            )

        inputs = {k: _to_model(v) for k, v in inputs.items()}
        inputs["proprio"] = _to_model(proprio.unsqueeze(0))
        inputs["domain_id"] = domain_id.to(device)

        # Inference
        steps = observation.metadata.get("steps", 10)
        t0 = time.perf_counter()
        with torch.inference_mode():
            action = (
                self._model.generate_actions(**inputs, steps=steps)
                .squeeze(0)
                .float()
                .cpu()
                .numpy()
            )
        dt = time.perf_counter() - t0
        logger.debug("X-VLA inference took %.4fs, action shape: %s", dt, action.shape)

        return ActionResult(
            action=action,
            info={"policy": "xvla", "inference_time": dt},
        )

    def reset(self) -> None:
        pass  # X-VLA is stateless per-request
