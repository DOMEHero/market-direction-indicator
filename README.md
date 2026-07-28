# Market Direction Indicator

Research code for estimating **upward force** and **downward force** from full-market Hyperliquid position-cost snapshots and fills, with strict timestamp consistency and post-T validation.

## What it produces

For BTC, ETH and BNB at 1-minute, 5-minute and 15-minute intervals:

- predicted upward force: expected future aggressive-buy notional per second;
- predicted downward force: expected future aggressive-sell notional per second;
- relative force balance in `[-1, 1]`;
- action decomposition into long add, long close, short add and short close;
- interactive K-line HTML charts with green upward-force bars and red downward-force bars at every timestamp;
- fill-based, position-state and state-reconstruction validation reports.

## Data contract

### `fills`

Required columns:

| column | meaning |
|---|---|
| `timestamp` | event time |
| `market` | BTC, ETH, BNB, ... |
| `trade_id` | unique trade/event identifier |
| `address` | account address |
| `side` | `B` buy or `A` sell |
| `size` | absolute fill quantity |
| `price` | fill price |
| `is_taker` | recommended; active side indicator |
| `start_position` | recommended; signed position immediately before fill |

Hyperliquid node/API aliases such as `coin`, `tid`, `time`, `user`, `sz`, `px`, `crossed` and `startPosition` are normalized automatically.

### `positions`

Required columns:

| column | meaning |
|---|---|
| `timestamp` | snapshot time |
| `market` | market symbol |
| `address` | account address |
| `side` | `long` or `short` |
| `size` | absolute open position quantity |
| `entry_price` | current average entry cost |

A zero position is represented by absence from that market snapshot.

## Installation

```bash
uv sync --extra dev
```

For Parquet input/output:

```bash
uv sync --extra dev --extra parquet
```

## Run a complete deterministic demo

```bash
uv run market-direction-indicator demo --output artifacts/demo --minutes 720
```

Open the dashboard:

```text
artifacts/demo/index.html
```

Or open an individual chart:

```text
artifacts/demo/1m/charts/BTC.html
artifacts/demo/5m/charts/ETH.html
artifacts/demo/15m/charts/BNB.html
```

## Run on historical data

```bash
uv run market-direction-indicator backtest \
  --fills data/fills.parquet \
  --positions data/positions.parquet \
  --markets BTC,ETH,BNB \
  --intervals 1m,5m,15m \
  --output artifacts/historical
```

## Historical data caveat

Hyperliquid's standard candle endpoint exposes only the most recent 5,000 candles. Official historical node fills are available in requester-pays S3 archives, but full historical position-cost snapshots are not supplied as a standard public S3 dataset. This repository therefore supports:

1. official node-fill ingestion;
2. recent candle download;
3. user/research-provider position snapshots;
4. a deterministic synthetic full-state dataset for CI and methodology checks.

A genuine test of the inventory/entry-cost portion requires historical full-market position snapshots. Running with fills alone can validate the flow component, but it cannot reproduce the full model described in the research brief.

## Validation outputs

Each interval writes:

```text
validation/metrics.csv
validation/calibration.csv
validation/position_validation.csv
validation/state_reconciliation.csv
validation/validation_report.md
```

The validation target is **future fills and future position changes**, not future price direction. See [`docs/MODEL.md`](docs/MODEL.md) and [`docs/DATA.md`](docs/DATA.md).

## Method summary

The implementation uses an expanding-window multi-output `ExtraTreesRegressor`. At each prediction timestamp, it trains only on rows whose entire future-label window has already elapsed. Early timestamps use an exponentially weighted baseline until enough training history exists.

The force outputs are:

```text
upward_force   = E[taker-buy notional in (T, T+H] | information at T] / H

downward_force = E[taker-sell notional in (T, T+H] | information at T] / H

balance = (upward_force - downward_force) / (upward_force + downward_force)
```

## Tests

```bash
uv run pytest
uv run ruff check .
```

## License

MIT
