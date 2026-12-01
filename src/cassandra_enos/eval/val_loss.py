"""Validation loss on the fixed, held-out split (FR-EVL-01).

This is the measure of gates G1 and G2. It reads the model and the validation
data and changes neither: no gradient is computed, no random number is drawn,
and the model is returned to the mode it was in (FR-EVL-07).
"""

from dataclasses import dataclass

import torch

from cassandra_enos.data.stream import DataError, ValidationSet
from cassandra_enos.device import DeviceInfo, Precision, autocast
from cassandra_enos.model.gpt import GPT


@dataclass(frozen=True)
class ValidationResult:
    # Mean cross-entropy per token, in nats.
    loss: float
    tokens: int
    split_checksum: str


@torch.no_grad()
def validation_loss(
    model: GPT,
    validation: ValidationSet,
    *,
    device: DeviceInfo,
    precision: Precision,
    batch_size: int,
) -> ValidationResult:
    was_training = model.training
    model.eval()
    total = 0.0
    tokens = 0
    try:
        for inputs, targets in validation.batches(batch_size):
            x = torch.from_numpy(inputs).to(device.torch_device)
            y = torch.from_numpy(targets).to(device.torch_device)
            with autocast(device, precision):
                loss_sum = model(x, y, reduction="sum")
            total += float(loss_sum.double().item())
            tokens += int(targets.size)
    finally:
        model.train(was_training)
    if tokens == 0:
        raise DataError("the validation split holds no full sequence")
    return ValidationResult(loss=total / tokens, tokens=tokens, split_checksum=validation.checksum)
