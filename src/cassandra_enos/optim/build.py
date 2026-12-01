"""Building the two optimizers and applying the schedules to them (FR-TRN-01, FR-TRN-02)."""

from dataclasses import dataclass

import torch

from cassandra_enos.config import Config
from cassandra_enos.model.gpt import GPT
from cassandra_enos.optim.muon import Muon
from cassandra_enos.optim.schedule import lr_multiplier, muon_momentum


@dataclass
class Optimizers:
    """Muon for the block matrices, AdamW for embeddings, the output layer and scalars."""

    muon: Muon
    adam: torch.optim.AdamW

    def named(self) -> dict[str, torch.optim.Optimizer]:
        return {"muon": self.muon, "adam": self.adam}

    def zero_grad(self) -> None:
        self.muon.zero_grad(set_to_none=True)
        self.adam.zero_grad(set_to_none=True)


def build_optimizers(model: GPT, config: Config, ns_dtype: torch.dtype) -> Optimizers:
    optim = config.optim
    groups = model.parameter_groups()
    muon = Muon(
        groups["matrix"],
        lr=optim.matrix_lr,
        momentum=optim.muon_momentum,
        nesterov=optim.muon_nesterov,
        ns_steps=optim.muon_ns_steps,
        weight_decay=optim.weight_decay,
        ns_dtype=ns_dtype,
    )
    adam_groups = [
        {"params": groups[name], "lr": lr, "name": name}
        for name, lr in (
            ("embedding", optim.embedding_lr),
            ("unembedding", optim.unembedding_lr),
            ("scalar", optim.scalar_lr),
        )
        if groups[name]
    ]
    adam = torch.optim.AdamW(
        adam_groups,
        betas=(optim.adam_beta1, optim.adam_beta2),
        eps=optim.adam_eps,
        weight_decay=0.0,
    )
    # The schedule multiplies each group's base rate, so the base is kept.
    for optimizer in (muon, adam):
        for group in optimizer.param_groups:
            group["base_lr"] = group["lr"]
    return Optimizers(muon=muon, adam=adam)


def apply_schedule(optimizers: Optimizers, step: int, config: Config) -> float:
    """Set every group's learning rate and Muon's momentum for ``step``.

    Returns the learning-rate multiplier, for logging.
    """
    multiplier = lr_multiplier(step, config.train.total_steps, config.schedule)
    for optimizer in (optimizers.muon, optimizers.adam):
        for group in optimizer.param_groups:
            group["lr"] = group["base_lr"] * multiplier
    momentum = muon_momentum(step, config.optim)
    for group in optimizers.muon.param_groups:
        group["momentum"] = momentum
    return multiplier
