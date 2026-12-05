#!/usr/bin/env bash

set -euo pipefail
cd "$(dirname "$0")"
export UV_CACHE_DIR="${UV_CACHE_DIR:-.uv-cache}"

command -v uv >/dev/null || { echo "uv not found: install it from https://docs.astral.sh/uv/" >&2; exit 1; }

uv sync --quiet --extra dev --extra gemini

if [[ "${1:-}" == "test" ]]; then
    shift
    exec uv run --no-sync pytest "$@"
fi

[[ -f .env ]] || { echo "Missing .env file: create it from .env.example and add your keys." >&2; exit 1; }

exec uv run --no-sync flyBackAndForth "$@"
