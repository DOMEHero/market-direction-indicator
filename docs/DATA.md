# Historical data ingestion

## Official fills

Hyperliquid publishes node fill archives in a requester-pays S3 bucket. Newer data is written in block-batched node-fill format. Download the relevant hourly objects, then parse them with:

```bash
uv run market-direction-indicator parse-node-fills \
  --input data/raw/20260101-12.jsonl \
  --output data/normalized/fills.csv.gz
```

The exact S3 object layout can change between older and newer archive formats, so inspect the bucket prefix with the AWS CLI before bulk downloads.

## Full position-cost snapshots

The core inventory model requires periodic full-market snapshots containing every open account's signed position and average entry price. These snapshots are not equivalent to candles or open interest. Store them under the schema documented in the README.

## Recommended snapshot cadence

For 1-minute analysis, record snapshots at least once per minute. More frequent snapshots improve fill-to-state reconciliation and make reversals easier to attribute. Keep raw event time and snapshot time distinct.

## Data integrity checks

Before fitting:

1. deduplicate by trade and account;
2. verify buy/sell and taker semantics;
3. replay fills between consecutive snapshots;
4. measure signed-position reconstruction error;
5. reject intervals with missing snapshots or large unexplained residuals.
