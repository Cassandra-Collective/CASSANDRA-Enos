#!/usr/bin/env bash
# Scan for committed secrets with gitleaks (SRS NFR-07).
#
#   scripts/secret_scan.sh             scan every commit in the repository
#   scripts/secret_scan.sh --staged    scan only the staged changes (pre-commit)
#   scripts/secret_scan.sh --dir PATH  scan the files under PATH (used by the tests)
#
# gitleaks is taken from $GITLEAKS, then from PATH, then from .cache/bin.
# If none exists, the pinned version is built with Go into .cache/bin.
set -euo pipefail

GITLEAKS_VERSION="v8.30.1"
# The module still declares its original path, so `go install` needs this one.
GITLEAKS_MODULE="github.com/zricethezav/gitleaks/v8"

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cache_bin="$root/.cache/bin"

find_gitleaks() {
    if [[ -n "${GITLEAKS:-}" ]]; then
        echo "$GITLEAKS"
    elif command -v gitleaks >/dev/null 2>&1; then
        command -v gitleaks
    elif [[ -x "$cache_bin/gitleaks" ]]; then
        echo "$cache_bin/gitleaks"
    elif command -v go >/dev/null 2>&1; then
        echo "secret scan: building gitleaks $GITLEAKS_VERSION with Go (first run only)" >&2
        mkdir -p "$cache_bin"
        GOBIN="$cache_bin" go install "$GITLEAKS_MODULE@$GITLEAKS_VERSION" >&2
        echo "$cache_bin/gitleaks"
    else
        echo "secret scan: gitleaks not found and Go is not installed." >&2
        echo "Install gitleaks $GITLEAKS_VERSION (https://github.com/gitleaks/gitleaks)" >&2
        echo "or install Go and rerun this script." >&2
        return 1
    fi
}

gitleaks="$(find_gitleaks)"
config="$root/.gitleaks.toml"
common=(--config "$config" --redact --no-banner --exit-code 1)

case "${1:-}" in
    --staged)
        cd "$root"
        exec "$gitleaks" git --pre-commit --staged "${common[@]}" .
        ;;
    --dir)
        [[ $# -eq 2 ]] || { echo "usage: $0 --dir PATH" >&2; exit 2; }
        exec "$gitleaks" dir "${common[@]}" "$2"
        ;;
    "")
        cd "$root"
        exec "$gitleaks" git "${common[@]}" .
        ;;
    *)
        echo "usage: $0 [--staged | --dir PATH]" >&2
        exit 2
        ;;
esac
