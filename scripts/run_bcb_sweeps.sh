#!/usr/bin/env bash
set -euo pipefail

# Run BCB DtT sweeps for levels 2, 3, and 4 sequentially.

echo "=== BCB DtT L2 ==="
python -m cia sweep --config cia/configs/sweeps/bcb_dtt_l2.yaml

echo "=== BCB DtT L3 ==="
python -m cia sweep --config cia/configs/sweeps/bcb_dtt_l3.yaml

echo "=== BCB DtT L4 ==="
python -m cia sweep --config cia/configs/sweeps/bcb_dtt_l4.yaml

echo "=== All BCB sweeps complete ==="
