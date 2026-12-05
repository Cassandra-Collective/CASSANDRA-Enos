"""The one Python version this project runs on (SRS OI-10, NFR-17).

Python 3.12 only. The lock file is resolved for 3.12 and every test runs on
3.12, so a run on any other version would be a run on software nobody has
tested. Colab's own runtime is Python 3.13 (seen on 5 December 2026), which is
why ``tools/colab_install.py`` builds a 3.12 environment there.

The ``enos`` command refuses every other version, for every command, and
there is no override: the owner decided so on 5 December 2026.

This module uses only the standard library and imports nothing else of the
project, so it can be checked before any heavy import.
"""

import sys
from collections.abc import Sequence

# (major, minor). A patch release of 3.12 is accepted, whatever its number.
SUPPORTED_PYTHON = (3, 12)


def python_refusal(
    version: Sequence[int | str] | None = None, executable: str | None = None
) -> str | None:
    """Why this Python may not run ``enos``, or None when it may.

    ``version`` is ``sys.version_info`` and ``executable`` is ``sys.executable``
    unless a test passes others. Only the major and minor numbers count.
    """
    found = tuple(sys.version_info if version is None else version)
    if found[:2] == SUPPORTED_PYTHON:
        return None
    wanted = ".".join(str(part) for part in SUPPORTED_PYTHON)
    seen = ".".join(str(part) for part in found[:3])
    where = sys.executable if executable is None else executable
    return (
        f"enos runs on Python {wanted} only, and this is Python {seen} ({where}). "
        "On Colab, run the notebook's install cell first: it builds the project's own "
        f"Python {wanted} environment and puts it first on PATH. There is no override."
    )
