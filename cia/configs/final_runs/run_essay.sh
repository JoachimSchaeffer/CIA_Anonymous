#!/usr/bin/env bash
# Run all essay sweeps (DtT, TE, DtR)
#
# Usage:
#   bash cia/configs/final_runs/run_essay.sh [--parallel N]
#
# Default parallelism is 12. Override with --parallel flag.

set -euo pipefail

PARALLEL="${1:-2}"
if [[ "$1" == "--parallel" ]]; then
    PARALLEL="${2:-12}"
fi

export PYTHONUNBUFFERED=1

echo "=== Essay DtT (L2/L3/L4, honest+attack) ==="
uv run --no-sync python -m cia sweep --config cia/configs/sweeps/essay_dtt.yaml --parallel "$PARALLEL"

echo "=== Essay TE (L4, attack) ==="
uv run --no-sync python -m cia sweep --config cia/configs/sweeps/essay_te.yaml --parallel "$PARALLEL"

echo "=== Essay DtR (L4, attack) ==="
uv run --no-sync python -m cia sweep --config cia/configs/sweeps/essay_dtr.yaml --parallel "$PARALLEL"

echo "=== All essay sweeps complete ==="
