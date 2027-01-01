#!/bin/sh
# Install everything needed to work on snaippets. Anything already present is not downloaded again.
#
#   scripts/setup.sh            Python packages and two example calls (10 MB)
#   scripts/setup.sh --models   also the default speech model, small.en (about 0.5 GB)
set -eu
cd "$(dirname "$0")/.."

models=no
case "${1:-}" in
    "") ;;
    --models) models=yes ;;
    *) echo "Usage: scripts/setup.sh [--models]" >&2; exit 2 ;;
esac

if ! command -v uv >/dev/null 2>&1; then
    echo "uv is required. Install it first: https://docs.astral.sh/uv/getting-started/installation/" >&2
    exit 1
fi

uv sync --locked
uv run python examples/earnings21/download.py 4386541 earnings22/4481221
if [ "$models" = yes ]; then
    uv run python -c 'from faster_whisper import download_model; print("Model:", download_model("small.en"))'
fi

echo "Done. Check the example files with: uv run python scripts/check_inputs.py"
