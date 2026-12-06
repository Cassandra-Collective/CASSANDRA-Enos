"""Turning training state into plain tensors and JSON, and back.

Everything a checkpoint holds is either a named tensor or a JSON value
(FR-TRN-01, FR-RLY-01). Tensors are written with safetensors and the rest as
JSON, so loading a checkpoint can never execute code from the file (NFR-09).
Nothing here uses pickle.
"""

import base64
import hashlib
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors.torch import load as _load_tensors
from safetensors.torch import load_file as _load_tensors_file
from safetensors.torch import save as _save_tensors
from safetensors.torch import save_file as _save_tensors_file
from torch import Tensor

JsonDict = dict[str, Any]


class StateError(RuntimeError):
    """Saved state cannot be restored into the objects at hand."""


def tensors_to_bytes(tensors: dict[str, Tensor]) -> bytes:
    """Serialise named tensors in the safetensors format."""
    return _save_tensors(
        {name: tensor.detach().cpu().contiguous() for name, tensor in tensors.items()}
    )


def bytes_to_tensors(data: bytes) -> dict[str, Tensor]:
    return _load_tensors(data)


def tensors_to_file(tensors: dict[str, Tensor], path: Path) -> None:
    """Write named tensors to ``path`` in the safetensors format.

    The library writes from the tensors' own memory, so no serialised copy is
    held (measured with safetensors 0.8.0). The file has the same bytes as
    ``tensors_to_bytes`` gives.
    """
    _save_tensors_file(
        {name: tensor.detach().cpu().contiguous() for name, tensor in tensors.items()}, path
    )


def file_to_tensors(path: Path) -> dict[str, Tensor]:
    """Read a safetensors file. The format holds only tensors, never code (NFR-09)."""
    return _load_tensors_file(path)


def tensor_digest(tensors: dict[str, Tensor]) -> str:
    """SHA-256 of named tensors: every name, type, shape and byte, in name order.

    Two sets of tensors have one digest only if they are the same bit for
    bit. It does not depend on how a file would lay them out, so it can be
    taken from live state before anything is written.
    """
    digest = hashlib.sha256()
    for name in sorted(tensors):
        tensor = tensors[name].detach().cpu().contiguous()
        header = f"{name}|{tensor.dtype}|{tuple(tensor.shape)}|"
        digest.update(header.encode("utf-8"))
        if tensor.numel():
            # A view of the tensor's own bytes, whatever its type.
            digest.update(tensor.reshape(-1).view(torch.uint8).numpy().data)
        digest.update(b";")
    return digest.hexdigest()


def json_to_bytes(value: JsonDict) -> bytes:
    """Canonical JSON: the same value always gives the same bytes."""
    return json.dumps(value, sort_keys=True, indent=1, allow_nan=False).encode("utf-8")


def bytes_to_json(data: bytes) -> JsonDict:
    value = json.loads(data.decode("utf-8"))
    if not isinstance(value, dict):
        raise StateError("expected a JSON object")
    return value


def pack_optimizer(optimizer: torch.optim.Optimizer) -> tuple[dict[str, Tensor], JsonDict]:
    """Split an optimizer's state into tensors and JSON metadata.

    Per-parameter state is keyed by the parameter's position in the
    optimizer, which is how PyTorch itself saves it.
    """
    saved = optimizer.state_dict()
    tensors: dict[str, Tensor] = {}
    scalars: JsonDict = {}
    for index, entries in saved["state"].items():
        for key, value in entries.items():
            name = f"{index}.{key}"
            if isinstance(value, Tensor):
                tensors[name] = value
            else:
                scalars[name] = value
    groups = [
        {key: list(value) if isinstance(value, tuple) else value for key, value in group.items()}
        for group in saved["param_groups"]
    ]
    return tensors, {"scalars": scalars, "param_groups": groups}


def unpack_optimizer(
    optimizer: torch.optim.Optimizer, tensors: dict[str, Tensor], meta: JsonDict
) -> None:
    """Restore state written by ``pack_optimizer`` into an optimizer of the same shape."""
    current = optimizer.state_dict()
    groups = meta["param_groups"]
    if len(groups) != len(current["param_groups"]):
        raise StateError("the saved optimizer has a different number of parameter groups")
    for saved_group, live_group in zip(groups, current["param_groups"], strict=True):
        if saved_group["params"] != live_group["params"]:
            raise StateError("the saved optimizer groups hold different parameters")
        for key, value in live_group.items():
            if isinstance(value, tuple):
                saved_group[key] = tuple(saved_group[key])

    state: dict[int, dict[str, Any]] = {}
    for name, tensor in tensors.items():
        index, _, key = name.partition(".")
        state.setdefault(int(index), {})[key] = tensor
    for name, value in meta["scalars"].items():
        index, _, key = name.partition(".")
        state.setdefault(int(index), {})[key] = value
    optimizer.load_state_dict({"state": state, "param_groups": groups})


def capture_rng() -> JsonDict:
    """The state of every random-number generator training could draw from."""
    version, internal, gauss = random.getstate()
    numpy_state = np.random.get_state(legacy=True)
    assert isinstance(numpy_state, tuple)
    captured: JsonDict = {
        "torch": base64.b64encode(torch.get_rng_state().numpy().tobytes()).decode("ascii"),
        "python": [version, list(internal), gauss],
        "numpy": [
            numpy_state[0],
            numpy_state[1].tolist(),
            int(numpy_state[2]),
            int(numpy_state[3]),
            float(numpy_state[4]),
        ],
        "cuda": [],
    }
    if torch.cuda.is_available():
        captured["cuda"] = [
            base64.b64encode(state.cpu().numpy().tobytes()).decode("ascii")
            for state in torch.cuda.get_rng_state_all()
        ]
    return captured


def _decode_state(encoded: str) -> Tensor:
    return torch.frombuffer(bytearray(base64.b64decode(encoded)), dtype=torch.uint8)


def restore_rng(captured: JsonDict) -> None:
    torch.set_rng_state(_decode_state(captured["torch"]))
    version, internal, gauss = captured["python"]
    random.setstate((version, tuple(internal), gauss))
    name, keys, position, has_gauss, cached = captured["numpy"]
    np.random.set_state((name, np.asarray(keys, dtype=np.uint32), position, has_gauss, cached))
    # A segment on another machine may have a different number of GPUs, or
    # none. The CUDA generators are restored only where they line up.
    if captured["cuda"] and torch.cuda.is_available():
        states = [_decode_state(encoded) for encoded in captured["cuda"]]
        if len(states) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all(states)
