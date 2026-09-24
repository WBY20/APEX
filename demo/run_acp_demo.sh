#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   APEX_ACP_CHECKPOINT=/path/to/apex_acp.pt \
#   ESMC_CHECKPOINT=/path/to/esmc_600m_weights.pth \
#   bash demo/run_acp_demo.sh

: "${APEX_ACP_CHECKPOINT:?Please set APEX_ACP_CHECKPOINT}"
: "${ESMC_CHECKPOINT:?Please set ESMC_CHECKPOINT}"

python scripts/acp/predict.py \
    --checkpoint "$APEX_ACP_CHECKPOINT" \
    --esmc-checkpoint "$ESMC_CHECKPOINT" \
    --input demo/demo_peptides.csv \
    --output demo/acp_predictions.csv

echo
echo "APEX-ACP demo completed."
echo "Output: demo/acp_predictions.csv"
