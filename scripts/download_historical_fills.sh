#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   ./scripts/download_historical_fills.sh 20260101 12 ./data/raw
#
# The Hyperliquid historical-data bucket is requester-pays. Configure AWS
# credentials and billing before running this script.

DATE="${1:?date required, e.g. 20260101}"
HOUR="${2:?hour required, e.g. 12}"
OUTPUT_DIR="${3:-data/raw}"
mkdir -p "$OUTPUT_DIR"

PREFIX="s3://hl-mainnet-node-data/node_fills_by_block/hourly/${DATE}/${HOUR}"
aws s3 cp "$PREFIX" "$OUTPUT_DIR/${DATE}-${HOUR}.jsonl" --request-payer requester

echo "Downloaded to $OUTPUT_DIR/${DATE}-${HOUR}.jsonl"
