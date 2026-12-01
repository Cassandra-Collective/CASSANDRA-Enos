"""The ``enos`` command line.

Each SRS command is a subcommand, added by the milestone that implements it.
Built so far: ``config``, ``tokenizer`` and ``data``.
"""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import cast

from cassandra_enos import __version__
from cassandra_enos.config import Config, ConfigError, named_configs
from cassandra_enos.data import (
    ChecksumMismatchError,
    FetchError,
    ManifestError,
    ShardFormatError,
    ShardStore,
    load_manifest,
)
from cassandra_enos.device import PRECISIONS, DeviceInfo, Precision
from cassandra_enos.model import (
    MemoryEstimateError,
    check_memory,
    count_parameters,
    estimate_training_memory,
)
from cassandra_enos.provenance import repo_root
from cassandra_enos.tokenizer import load_tokenizer, tokenizer_names

_GIB = 1 << 30
DEFAULT_CACHE_DIR = Path("local") / "cache"


def _load_config(name_or_path: str) -> Config:
    if name_or_path.endswith(".toml") or "/" in name_or_path:
        return Config.load(Path(name_or_path))
    return Config.named(name_or_path)


def _config_list(_: argparse.Namespace) -> int:
    for name in named_configs():
        config = Config.named(name)
        print(f"{name:<8} {config.meta.status:<12} {config.meta.description}")
    return 0


def _config_show(args: argparse.Namespace) -> int:
    config = _load_config(args.config)
    model = config.model
    parameters = count_parameters(model, config.tokenizer.vocab_size)
    precision: Precision = args.precision or cast(Precision, config.train.precision)
    memory = estimate_training_memory(config, precision)

    print(f"config          {config.meta.name}")
    print(f"status          {config.meta.status}")
    if config.is_provisional:
        print(f"                {config.meta.provisional_reason}")
    print(f"canonical hash  {config.canonical_hash()}")
    print(
        f"model           depth {model.depth}, width {model.width}, {model.n_heads} heads, "
        f"context {model.context_length}"
    )
    print(f"tokenizer       {config.tokenizer.name}, {config.tokenizer.vocab_size:,} tokens")
    print(f"parameters      {parameters.total:,}")
    print(f"  matrices      {parameters.matrix:,}")
    print(f"  embeddings    {parameters.embedding:,}")
    print(f"  output layer  {parameters.unembedding:,}")
    print(f"  scalars       {parameters.scalar:,}")
    print(
        f"memory estimate {memory.total / _GIB:.2f} GiB in {precision} at "
        f"{config.train.micro_batch} sequences per forward pass (arithmetic, not calibrated)"
    )
    print(f"  weights       {memory.weights / _GIB:.2f} GiB")
    print(f"  gradients     {memory.gradients / _GIB:.2f} GiB")
    print(f"  optimizer     {memory.optimizer_state / _GIB:.2f} GiB")
    print(f"  activations   {memory.activations / _GIB:.2f} GiB")

    if args.gpu_memory_gb is not None:
        gpu = DeviceInfo(
            kind="cuda",
            name="stated",
            gpu_type=f"a {args.gpu_memory_gb:g} GB GPU",
            total_memory_bytes=int(args.gpu_memory_gb * 1e9),
            supported_precisions=PRECISIONS,
        )
        try:
            check_memory(memory, gpu)
        except MemoryEstimateError as error:
            print(f"fit             NO: {error}")
            return 1
        print(f"fit             the estimate is within {args.gpu_memory_gb:g} GB")
    return 0


def _tokenizer(args: argparse.Namespace) -> int:
    tokenizer = load_tokenizer(args.name)
    print(f"tokenizer   {tokenizer.name}")
    print(f"vocab size  {tokenizer.vocab_size}")
    print(f"vocab hash  {tokenizer.vocab_hash}")
    if args.encode is not None:
        print(f"tokens      {tokenizer.encode(args.encode)}")
    return 0


def _manifest_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() or path.exists() else repo_root() / path


def _data_info(args: argparse.Namespace) -> int:
    manifest = load_manifest(_manifest_path(args.manifest))
    print(f"dataset             {manifest.name}")
    print(f"language            {manifest.language}")
    print(f"licence             {manifest.licence}")
    print(f"train shards        {len(manifest.split('train'))}")
    print(f"val shards          {len(manifest.split('val'))}")
    print(f"manifest hash       {manifest.identity_hash()}")
    print(f"val split checksum  {manifest.val_split_checksum()}")
    return 0


def _data_prepare(args: argparse.Namespace) -> int:
    manifest = load_manifest(_manifest_path(args.manifest))
    store = ShardStore(manifest, load_tokenizer(args.tokenizer), Path(args.cache_dir))
    splits = [args.split] if args.split else ["train", "val"]
    for split in splits:
        indices = range(store.count(split)) if args.shards is None else args.shards
        for index in indices:
            if not 0 <= index < store.count(split):
                raise ManifestError(f"the {split} split has no shard {index}")
            tokens = store.tokens(split, index)
            name = manifest.split(split)[index].name
            print(f"{split} {index} {name}: verified, {len(tokens):,} tokens")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="enos",
        description="Train, relay and evaluate the Cassandra Enos model.",
    )
    parser.add_argument("--version", action="version", version=f"cassandra-enos {__version__}")
    commands = parser.add_subparsers(dest="command", metavar="COMMAND")

    config = commands.add_parser("config", help="list named configs or inspect one")
    config_commands = config.add_subparsers(dest="config_command", required=True)
    config_list = config_commands.add_parser("list", help="list the named configs")
    config_list.set_defaults(handler=_config_list)
    config_show = config_commands.add_parser(
        "show", help="print a config's hash, parameter count and memory estimate"
    )
    config_show.add_argument("config", help="a config name such as g1, or a path to a .toml file")
    config_show.add_argument(
        "--gpu-memory-gb", type=float, help="check the memory estimate against this much memory"
    )
    config_show.add_argument(
        "--precision", choices=PRECISIONS, help="estimate for this precision mode"
    )
    config_show.set_defaults(handler=_config_show)

    tokenizer = commands.add_parser("tokenizer", help="load a tokenizer and print its hash")
    tokenizer.add_argument("name", choices=tokenizer_names())
    tokenizer.add_argument("--encode", metavar="TEXT", help="also print the token ids of TEXT")
    tokenizer.set_defaults(handler=_tokenizer)

    data = commands.add_parser("data", help="inspect a dataset, or fetch, verify and tokenise it")
    data_commands = data.add_subparsers(dest="data_command", required=True)
    data_info = data_commands.add_parser("info", help="print a manifest's hash and split checksum")
    data_info.add_argument("manifest", help="path of a dataset manifest")
    data_info.set_defaults(handler=_data_info)
    data_prepare = data_commands.add_parser(
        "prepare", help="fetch shards, verify their checksums and tokenise them"
    )
    data_prepare.add_argument("manifest", help="path of a dataset manifest")
    data_prepare.add_argument("--tokenizer", required=True, choices=tokenizer_names())
    data_prepare.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))
    data_prepare.add_argument("--split", choices=("train", "val"))
    data_prepare.add_argument("--shards", type=int, nargs="+", metavar="INDEX")
    data_prepare.set_defaults(handler=_data_prepare)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    handler = getattr(args, "handler", None)
    if handler is None:
        parser.print_help()
        return 0
    try:
        return int(handler(args))
    except (
        ConfigError,
        ManifestError,
        ChecksumMismatchError,
        FetchError,
        ShardFormatError,
    ) as error:
        print(f"enos: error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
