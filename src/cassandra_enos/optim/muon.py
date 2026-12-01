"""Muon: momentum followed by orthogonalisation of the update (FR-TRN-01).

Muon is used for the weight matrices inside the transformer blocks. For each
matrix it keeps one momentum buffer, replaces the momentum-averaged gradient
by an approximately orthogonal matrix with the same row and column spaces,
and steps along that.

The orthogonalisation is the Newton-Schulz iteration with the quintic
coefficients published with the optimizer (Jordan et al., "Muon: an optimizer
for the hidden layers of neural networks", 2024). This implementation is
written for this repository from that description.
"""

from collections.abc import Callable, Iterable
from typing import Any

import torch
from torch import Tensor

# Coefficients of the quintic iteration X <- aX + b(XX^T)X + c(XX^T)^2 X.
_NS_COEFFICIENTS = (3.4445, -4.7750, 2.0315)
_NS_EPS = 1e-7


def orthogonalise(update: Tensor, steps: int, dtype: torch.dtype) -> Tensor:
    """Push the singular values of a matrix towards one, keeping its singular vectors.

    The result is only approximately orthogonal: the iteration is tuned to
    move fast, and leaves singular values in a band around one.
    """
    if update.ndim != 2:
        raise ValueError("Muon orthogonalises matrices only")
    a, b, c = _NS_COEFFICIENTS
    x = update.to(dtype)
    # The iteration works on a wide matrix, so a tall one is transposed.
    tall = x.size(0) > x.size(1)
    if tall:
        x = x.T
    x = x / (x.norm() + _NS_EPS)
    for _ in range(steps):
        gram = x @ x.T
        x = a * x + (b * gram + c * gram @ gram) @ x
    result: Tensor = x.T if tall else x
    return result


class Muon(torch.optim.Optimizer):
    """Muon for two-dimensional parameters. All state lives in ``state_dict()``."""

    def __init__(
        self,
        params: Iterable[Tensor],
        *,
        lr: float,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        weight_decay: float = 0.0,
        ns_dtype: torch.dtype = torch.float32,
    ) -> None:
        defaults: dict[str, Any] = {
            "lr": lr,
            "momentum": momentum,
            "nesterov": nesterov,
            "ns_steps": ns_steps,
            "weight_decay": weight_decay,
        }
        super().__init__(params, defaults)
        # The compute type of the orthogonalisation. It follows the segment's
        # precision mode and is not part of the saved state.
        self.ns_dtype = ns_dtype

    @torch.no_grad()
    def step(self, closure: Callable[[], float] | None = None) -> float | None:  # type: ignore[override]
        if closure is not None:
            raise ValueError("Muon does not take a closure")
        for group in self.param_groups:
            lr: float = group["lr"]
            momentum: float = group["momentum"]
            for parameter in group["params"]:
                gradient = parameter.grad
                if gradient is None:
                    continue
                state = self.state[parameter]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(gradient)
                buffer: Tensor = state["momentum_buffer"]
                buffer.lerp_(gradient, 1.0 - momentum)
                update = gradient.lerp(buffer, momentum) if group["nesterov"] else buffer
                update = orthogonalise(update, group["ns_steps"], self.ns_dtype)
                # A tall matrix gets a proportionally larger step.
                scale = max(1.0, parameter.size(0) / parameter.size(1)) ** 0.5
                if group["weight_decay"]:
                    parameter.mul_(1.0 - lr * group["weight_decay"])
                parameter.add_(update.to(parameter.dtype), alpha=-lr * scale)
        return None
