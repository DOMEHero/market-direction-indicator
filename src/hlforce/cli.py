from __future__ import annotations

from pathlib import Path
from typing import Annotated

import pandas as pd
import typer

from .hyperliquid import download_candles, parse_node_fills
from .io import read_table, write_table
from .pipeline import PipelineConfig, run_pipeline
from .synthetic import SyntheticConfig, generate_synthetic_data

app = typer.Typer(no_args_is_help=True, help="Hyperliquid upward/downward force research toolkit.")


def _split(value: str) -> tuple[str, ...]:
    return tuple(item.strip() for item in value.split(",") if item.strip())


@app.command()
def backtest(
    fills: Annotated[Path, typer.Option(exists=True, readable=True)],
    positions: Annotated[Path, typer.Option(exists=True, readable=True)],
    output: Annotated[Path, typer.Option()] = Path("artifacts/backtest"),
    markets: Annotated[str, typer.Option()] = "BTC,ETH,BNB",
    intervals: Annotated[str, typer.Option()] = "1m,5m,15m",
    horizon_bars: Annotated[int, typer.Option(min=1)] = 1,
    min_train_bars: Annotated[int, typer.Option(min=30)] = 180,
    refit_every: Annotated[int, typer.Option(min=1)] = 60,
) -> None:
    """Run multi-market, multi-timeframe no-lookahead backtests."""
    predictions = run_pipeline(
        read_table(fills),
        read_table(positions),
        output,
        PipelineConfig(
            markets=tuple(x.upper() for x in _split(markets)),
            intervals=_split(intervals),
            horizon_bars=horizon_bars,
            min_train_bars=min_train_bars,
            refit_every=refit_every,
        ),
    )
    typer.echo(f"Wrote {len(predictions):,} timestamp predictions to {output}")


@app.command()
def demo(
    output: Annotated[Path, typer.Option()] = Path("artifacts/demo"),
    minutes: Annotated[int, typer.Option(min=240)] = 720,
    accounts: Annotated[int, typer.Option(min=20)] = 80,
    intervals: Annotated[str, typer.Option()] = "1m,5m,15m",
) -> None:
    """Generate deterministic synthetic full-market data and run the complete pipeline."""
    fills, positions = generate_synthetic_data(
        SyntheticConfig(minutes=minutes, accounts_per_market=accounts)
    )
    data_dir = output / "data"
    write_table(fills, data_dir / "fills.csv.gz")
    write_table(positions, data_dir / "positions.csv.gz")
    predictions = run_pipeline(
        fills,
        positions,
        output,
        PipelineConfig(
            intervals=_split(intervals),
            min_train_bars=max(60, min(180, minutes // 3)),
            refit_every=max(15, min(60, minutes // 12)),
        ),
    )
    typer.echo(f"Demo complete: {len(predictions):,} predictions in {output}")


@app.command("download-candles")
def download_candles_command(
    market: Annotated[str, typer.Option()] = "BTC",
    interval: Annotated[str, typer.Option()] = "1m",
    start: Annotated[str, typer.Option(help="ISO-8601 timestamp")]= "2026-01-01T00:00:00Z",
    end: Annotated[str, typer.Option(help="ISO-8601 timestamp")]= "2026-01-02T00:00:00Z",
    output: Annotated[Path, typer.Option()] = Path("data/candles.csv.gz"),
) -> None:
    """Download recent Hyperliquid candles (API limit: most recent 5,000 candles)."""
    frame = download_candles(
        market=market,
        interval=interval,
        start=pd.Timestamp(start),
        end=pd.Timestamp(end),
    )
    write_table(frame, output)
    typer.echo(f"Wrote {len(frame):,} candles to {output}")


@app.command("parse-node-fills")
def parse_node_fills_command(
    input: Annotated[Path, typer.Option(exists=True, readable=True)],
    output: Annotated[Path, typer.Option()] = Path("data/normalized/fills.csv.gz"),
) -> None:
    """Normalize block-batched Hyperliquid node fill JSONL."""
    frame = parse_node_fills(input)
    write_table(frame, output)
    typer.echo(f"Wrote {len(frame):,} raw fill records to {output}")


if __name__ == "__main__":
    app()
