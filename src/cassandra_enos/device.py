"""The device a segment runs on, and the precision it computes in.

Weights are always fp32. The forward and backward passes run in the run's
precision mode: bf16 where the GPU supports it, fp16 on a GPU that does not
(a T4), fp32 on a CPU (FR-MOD-07, FR-BEN-03).

A run has one precision mode, set in its config. A device that cannot compute
in that mode is refused unless the config allows mixing (FR-RLY-11).

Nothing in this module has been exercised on a GPU. The CUDA branches are
written from PyTorch's documentation and are unverified until G0.
"""

from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import Literal

import torch

Precision = Literal["bf16", "fp16", "fp32"]
PRECISIONS: tuple[Precision, ...] = ("bf16", "fp16", "fp32")

_DTYPES: dict[Precision, torch.dtype] = {
    "bf16": torch.bfloat16,
    "fp16": torch.float16,
    "fp32": torch.float32,
}

# Substrings of the CUDA device name mapped to the label used in logs and records.
_GPU_LABELS: tuple[tuple[str, str], ...] = (
    ("A100", "A100"),
    ("L4", "L4"),
    ("T4", "T4"),
)


class PrecisionMismatchError(RuntimeError):
    """The device cannot compute in the run's precision mode."""


@dataclass(frozen=True)
class DeviceInfo:
    kind: Literal["cpu", "cuda"]
    name: str
    gpu_type: str
    total_memory_bytes: int | None
    # Precision modes this device can compute in, most preferred first.
    supported_precisions: tuple[Precision, ...]

    @property
    def torch_device(self) -> torch.device:
        return torch.device("cuda:0" if self.kind == "cuda" else "cpu")

    @property
    def preferred_precision(self) -> Precision:
        return self.supported_precisions[0]


def normalise_gpu_name(name: str) -> str:
    """Map a CUDA device name such as "Tesla T4" or "NVIDIA L4" to its label."""
    upper = name.upper()
    for needle, label in _GPU_LABELS:
        if needle in upper:
            return label
    return name.strip() or "unknown"


def cpu_device() -> DeviceInfo:
    return DeviceInfo(
        kind="cpu",
        name="cpu",
        gpu_type="cpu",
        total_memory_bytes=None,
        supported_precisions=("fp32", "bf16"),
    )


def detect_device() -> DeviceInfo:
    """The single device this process trains on: the first GPU, or the CPU (FR-TRN-07)."""
    if not torch.cuda.is_available():
        return cpu_device()
    name = torch.cuda.get_device_name(0)
    total = int(torch.cuda.get_device_properties(0).total_memory)
    # Emulated bf16 is slow, so a GPU without native support (a T4) uses fp16.
    native_bf16 = bool(torch.cuda.is_bf16_supported(including_emulation=False))
    supported: tuple[Precision, ...] = ("bf16", "fp16", "fp32") if native_bf16 else ("fp16", "fp32")
    return DeviceInfo(
        kind="cuda",
        name=name,
        gpu_type=normalise_gpu_name(name),
        total_memory_bytes=total,
        supported_precisions=supported,
    )


def resolve_precision(requested: Precision, device: DeviceInfo, *, allow_mixed: bool) -> Precision:
    """The precision a segment computes in on ``device`` (FR-RLY-11).

    Returns ``requested`` when the device supports it. Otherwise the device's
    preferred mode is used only if the run's config allows mixing; if it does
    not, the segment is refused.
    """
    if requested in device.supported_precisions:
        return requested
    if allow_mixed:
        return device.preferred_precision
    raise PrecisionMismatchError(
        f"the run computes in {requested}, but {device.gpu_type} supports only "
        f"{', '.join(device.supported_precisions)}. Refusing to mix precision modes in one run. "
        "Set train.allow_mixed_precision in the run's config to allow it."
    )


def compute_dtype(precision: Precision) -> torch.dtype:
    return _DTYPES[precision]


def autocast(device: DeviceInfo, precision: Precision) -> AbstractContextManager[None]:
    """Mixed-precision context for the forward pass. A no-op in fp32."""
    return torch.autocast(
        device_type=device.kind,
        dtype=_DTYPES[precision],
        enabled=precision != "fp32",
    )


def needs_grad_scaler(device: DeviceInfo, precision: Precision) -> bool:
    """fp16 gradients underflow without loss scaling; bf16 and fp32 do not need it."""
    return device.kind == "cuda" and precision == "fp16"
