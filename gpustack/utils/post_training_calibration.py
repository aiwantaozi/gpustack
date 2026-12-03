"""Identify equivalent GPU and immutable runner configurations."""

import hashlib
import json
import re

from gpustack.schemas.workers import GPUDeviceStatus


def training_image_digest(reference: str | None) -> str | None:
    if not reference:
        return None
    digest = reference.rsplit("@", 1)[-1]
    return digest if re.fullmatch(r"sha256:[a-f0-9]{64}", digest) else None


def calibration_device_signature(
    device: GPUDeviceStatus, image_digest: str | None
) -> str | None:
    """Use the same physical GPU and software stack for qualified calibration."""
    fields = [
        training_image_digest(image_digest),
        device.uuid,
        device.name,
        device.compute_capability,
        device.driver_version,
        device.runtime_version,
        device.memory.total if device.memory else None,
    ]
    if not all(fields):
        return None
    return hashlib.sha256(
        json.dumps(fields, separators=(",", ":")).encode()
    ).hexdigest()
