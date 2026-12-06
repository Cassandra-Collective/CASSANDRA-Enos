"""Opening a checkpoint store from its name (FR-RLY-13, NFR-07).

A store is named the same way everywhere: on the command line, in the
``ENOS_STORE`` variable and in a task handed to a child process.

- ``hf:<organisation>/<repository>`` is a Hugging Face repository. The token
  is read by the client library from the ``HF_TOKEN`` environment variable,
  never by this program.
- ``local:<folder>``, or a plain path, is a folder on local disk.
"""

import re
from pathlib import Path

from cassandra_enos.relay.hf import HubStorage
from cassandra_enos.relay.hub import HuggingFaceHub
from cassandra_enos.relay.local import LocalFolderStorage
from cassandra_enos.relay.storage import Storage, StorageError

_HUB_REPOSITORY = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*")


class StoreNameError(StorageError):
    """A store's name cannot be read."""


def open_named_store(
    spec: str, *, hub_atomic: bool = False, retry_seconds: float | None = None
) -> Storage:
    """The store that ``spec`` names.

    ``hub_atomic`` says whether a baton claim may rely on the Hugging Face
    store's conditional write alone (``relay.hub_conditional_write_atomic``).
    ``retry_seconds`` is how long one write to the Hugging Face store is
    retried; None leaves the store's own five minutes. Neither matters for a
    folder.
    """
    if not spec:
        raise StoreNameError("the checkpoint store has no name")
    scheme, separator, rest = spec.partition(":")
    if separator and scheme == "hf":
        if not _HUB_REPOSITORY.fullmatch(rest):
            raise StoreNameError(
                f"a Hugging Face store is named hf:<organisation>/<repository>, not {spec!r}"
            )
        if retry_seconds is None:
            return HubStorage(HuggingFaceHub(rest), atomic=hub_atomic)
        return HubStorage(HuggingFaceHub(rest), atomic=hub_atomic, retry_seconds=retry_seconds)
    return LocalFolderStorage(Path(rest if separator and scheme == "local" else spec))
