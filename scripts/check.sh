#!/usr/bin/env bash
# Run every check CI runs, in the same order (SRS NFR-07, NFR-14, NFR-17, NFR-18).
#
#   scripts/check.sh              all checks, then the CPU tests
#   scripts/check.sh --no-tests   all checks without the tests
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

run_tests=1
case "${1:-}" in
    --no-tests) run_tests=0 ;;
    "") ;;
    *) echo "usage: $0 [--no-tests]" >&2; exit 2 ;;
esac

step() { printf '\n== %s\n' "$1"; }

step "Lock file matches pyproject.toml (NFR-17)"
uv lock --check

step "Formatter (NFR-18)"
uv run --frozen ruff format --check .

step "Linter (NFR-18)"
uv run --frozen ruff check .

step "Type checker (NFR-18)"
uv run --frozen mypy

step "Secret scan of every commit (NFR-07)"
scripts/secret_scan.sh

if [[ "$run_tests" -eq 1 ]]; then
    step "CPU tests (NFR-14)"
    uv run --frozen pytest
fi

printf '\nAll checks passed.\n'
