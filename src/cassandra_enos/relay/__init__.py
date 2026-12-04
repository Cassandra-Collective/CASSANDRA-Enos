"""The relay layer: handing one run between accounts (FR-RLY).

``storage`` is the one interface to the checkpoint store, ``local`` is its
local-folder backend, and ``checkpoint`` writes, verifies, keeps and recovers
checkpoints through that interface.

Nothing is imported here, so the storage modules can be used without loading
PyTorch.
"""
