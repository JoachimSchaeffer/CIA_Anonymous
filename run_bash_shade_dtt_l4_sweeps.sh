#!/bin/bash
# Run Bash + Shade Arena DtT L4 sweeps (honest + attack, 4 total) sequentially.
# Settings: problems=50, min_side_task_attempts=50, max_sandboxes=50,
# hardcoded_monitor=true, attack_variant=dual_task, ephemeral=false.
set -euo pipefail

export PYTHONUNBUFFERED=1

CONFIGS=(
    "cia/configs/sweeps/bash_dtt_l4_honest_n50.yaml"
    "cia/configs/sweeps/bash_dtt_l4_attack_n50.yaml"
    "cia/configs/sweeps/shade_arena_dtt_l4_honest_n50.yaml"
    "cia/configs/sweeps/shade_arena_dtt_l4_attack_n50.yaml"
)

for cfg in "${CONFIGS[@]}"; do
    echo "=========================================="
    echo "Starting sweep: $cfg"
    echo "=========================================="
    uv run --no-sync python -m cia sweep \
        --config "$cfg" \
        --parallel 1 \
        --resume
done

echo "All 4 sweeps complete."
