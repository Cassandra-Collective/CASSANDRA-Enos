"""Parameter counts and the training-memory estimate (FR-MOD-09).

The parameter count is exact and computed from the config alone, so it works
for a model too large to build on the machine at hand.

The memory estimate is arithmetic. It has not been calibrated against any
GPU: the first real numbers come from the G0 benchmark's peak-memory
readings. Until then it can be wrong in either direction, which is why the
refusal it drives has an explicit, recorded override.
"""

from dataclasses import dataclass

from cassandra_enos.config import Config, ModelConfig
from cassandra_enos.device import DeviceInfo, Precision

_FP32_BYTES = 4
# Allowance for the allocator's rounding and fragmentation.
_OVERHEAD = 1.10


class MemoryEstimateError(RuntimeError):
    """The estimated training memory exceeds the GPU's memory."""


@dataclass(frozen=True)
class ParameterCount:
    matrix: int
    embedding: int
    unembedding: int
    scalar: int

    @property
    def total(self) -> int:
        return self.matrix + self.embedding + self.unembedding + self.scalar


@dataclass(frozen=True)
class MemoryEstimate:
    weights: int
    gradients: int
    optimizer_state: int
    activations: int

    @property
    def total(self) -> int:
        subtotal = self.weights + self.gradients + self.optimizer_state + self.activations
        return int(subtotal * _OVERHEAD)


def count_parameters(model: ModelConfig, vocab_size: int) -> ParameterCount:
    """Exact parameter counts by optimizer group."""
    width = model.width
    matrix = model.depth * (4 + 2 * model.mlp_ratio) * width * width
    embedding = model.value_embedding_tables * vocab_size * width
    if not model.tied_embeddings:
        embedding += vocab_size * width
    if model.position == "learned":
        embedding += model.context_length * width
    unembedding = vocab_size * width
    scalar = 2 * model.value_embedding_tables
    if model.norm == "layernorm":
        scalar += (2 * model.depth + 2) * width
    return ParameterCount(
        matrix=matrix, embedding=embedding, unembedding=unembedding, scalar=scalar
    )


def estimate_training_memory(config: Config, precision: Precision) -> MemoryEstimate:
    """Estimated peak training memory in bytes for one micro-batch.

    Weights, gradients and optimizer state are fp32: 4 bytes each per
    parameter, with one extra buffer for Muon and two for AdamW. Activations
    are counted per token: the tensors each block keeps for the backward
    pass, and the logits, which dominate at a large vocabulary.
    """
    model = config.model
    vocab = config.tokenizer.vocab_size
    count = count_parameters(model, vocab)
    adam_parameters = count.embedding + count.unembedding + count.scalar

    compute_bytes = 4 if precision == "fp32" else 2
    tokens = config.train.micro_batch * model.context_length
    # Per token and block: attention keeps about 11 tensors of the model
    # width, the MLP about 2 of the width and 3 of the hidden size.
    per_block = (13 + 3 * model.mlp_ratio) * model.width * compute_bytes
    # Per token: logits before and after the soft-cap in the compute type,
    # then the fp32 copy and its gradient inside the loss.
    per_token_logits = vocab * (2 * compute_bytes + 2 * _FP32_BYTES)
    embeddings = (2 + model.value_embedding_tables) * model.width * compute_bytes
    activations = tokens * (model.depth * per_block + per_token_logits + embeddings)

    return MemoryEstimate(
        weights=count.total * _FP32_BYTES,
        gradients=count.total * _FP32_BYTES,
        optimizer_state=count.matrix * _FP32_BYTES + adam_parameters * 2 * _FP32_BYTES,
        activations=activations,
    )


def check_memory(
    estimate: MemoryEstimate, device: DeviceInfo, *, allow_overrun: bool = False
) -> bool:
    """Refuse to start when the estimate exceeds the GPU's memory (FR-MOD-09).

    Returns True when the estimate was over and the override let it through,
    so the caller can record that. On a device with no known memory limit (a
    CPU) there is nothing to compare against and the check passes.
    """
    limit = device.total_memory_bytes
    if limit is None or estimate.total <= limit:
        return False
    if allow_overrun:
        return True
    gib = 1 << 30
    raise MemoryEstimateError(
        f"estimated training memory is {estimate.total / gib:.1f} GiB, but {device.gpu_type} "
        f"has {limit / gib:.1f} GiB. Lower train.micro_batch_size, or pass the explicit "
        "override, which is recorded. The estimate is arithmetic and not yet calibrated."
    )
