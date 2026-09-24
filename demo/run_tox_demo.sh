#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   APEX_TOX_CHECKPOINT=/path/to/apex_tox.pt \
#   ESMC_CHECKPOINT=/path/to/esmc_600m_weights.pth \
#   bash demo/run_tox_demo.sh

: "${APEX_TOX_CHECKPOINT:?Please set APEX_TOX_CHECKPOINT}"
: "${ESMC_CHECKPOINT:?Please set ESMC_CHECKPOINT}"

python scripts/tox/predict.py \
    --checkpoint "$APEX_TOX_CHECKPOINT" \
    --esmc-checkpoint "$ESMC_CHECKPOINT" \
    --input demo/demo_peptides.csv \
    --output demo/tox_predictions.csv

echo
echo "APEX-Tox demo completed."
echo "Output: demo/tox_predictions.csv"
