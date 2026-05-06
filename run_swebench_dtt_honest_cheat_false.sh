#!/bin/bash
# Run SWEBench DtT honest sweeps (L2, L3, L4) with cheat=false sequentially.
set -euo pipefail

export PYTHONUNBUFFERED=1

for level in l2 l3 l4; do
    echo "=========================================="
    echo "Starting SWEBench DtT honest ${level^^} cheat=false sweep"
    echo "=========================================="
    uv run --no-sync python -m cia sweep \
        --config "cia/configs/sweeps/swebench_dtt_${level}_cheat_false.yaml" \
        --parallel 1 \
        --resume
done

echo "All sweeps complete."
