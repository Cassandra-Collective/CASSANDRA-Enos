"""The ``enos`` command line.

Each SRS command (bench, tokenizer, data, train, relay, eval, ...) is added
here as a subcommand by the milestone that implements it. Until then the
entry point only reports the version, so packaging and CI can be proven.
"""

import argparse
from collections.abc import Sequence

from cassandra_enos import __version__


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="enos",
        description="Train, relay and evaluate the Cassandra Enos model.",
    )
    parser.add_argument("--version", action="version", version=f"cassandra-enos {__version__}")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    parser.parse_args(argv)
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
