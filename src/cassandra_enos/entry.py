"""Where the ``enos`` command starts.

The Python version is checked here, before the command line and PyTorch are
imported, so the refusal on a wrong Python is the project's own message and
not whatever an import happens to raise there (SRS OI-10).
"""

import sys
from collections.abc import Sequence

from cassandra_enos.pyguard import python_refusal


def main(argv: Sequence[str] | None = None) -> int:
    refusal = python_refusal()
    if refusal is not None:
        print(f"enos: error: {refusal}", file=sys.stderr)
        return 2
    from cassandra_enos.cli import main as run_command

    return run_command(argv)


if __name__ == "__main__":
    raise SystemExit(main())
