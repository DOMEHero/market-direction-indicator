from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .chart import make_force_chart, write_dashboard_index
from .features import FeatureConfig, build_dataset
from .io import write_table
from .model import BacktestConfig, walk_forward_predict
from .schema import normalize_fills, normalize_positions
from .transitions import infer_actions
from .validation import validate_predictions, write_validation_report


@dataclass(frozen=True)
class PipelineConfig:
    markets: tuple[str, ...] = ("BTC", "ETH", "BNB")
    intervals: tuple[str, ...] = ("1m", "5m", "15m")
    horizon_bars: int = 1
    min_train_bars: int = 180
    refit_every: int = 60
    random_state: int = 42
    deadzone: float = 0.05


def run_pipeline(
    fills: pd.DataFrame,
    positions: pd.DataFrame,
    output_dir: str | Path,
    config: PipelineConfig,
) -> pd.DataFrame:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    fills = normalize_fills(fills)
    positions = normalize_positions(positions)
    fills = fills[fills["market"].isin(config.markets)]
    positions = positions[positions["market"].isin(config.markets)]
    action_fills = infer_actions(fills)

    all_predictions: list[pd.DataFrame] = []
    all_metrics: list[pd.DataFrame] = []
    for interval in config.intervals:
        feature_config = FeatureConfig(interval=interval, horizon_bars=config.horizon_bars)
        dataset, feature_columns, target_columns = build_dataset(fills, positions, feature_config)
        predictions = walk_forward_predict(
            dataset,
            feature_columns,
            target_columns,
            BacktestConfig(
                min_train_bars=config.min_train_bars,
                refit_every=config.refit_every,
                horizon_bars=config.horizon_bars,
                random_state=config.random_state,
            ),
            interval=interval,
        )
        interval_dir = output / interval
        write_table(predictions, interval_dir / "predictions.csv.gz")
        bundle = validate_predictions(
            predictions,
            positions,
            action_fills,
            interval=interval,
            horizon_bars=config.horizon_bars,
            deadzone=config.deadzone,
        )
        write_validation_report(bundle, interval_dir / "validation")
        all_metrics.append(bundle.summary)

        for market, frame in predictions.groupby("market", observed=True):
            make_force_chart(
                frame,
                title=f"{market} {interval} — predicted upward/downward force",
                output_path=interval_dir / "charts" / f"{market}.html",
            )
        all_predictions.append(predictions)

    combined = pd.concat(all_predictions, ignore_index=True)
    write_table(combined, output / "all_predictions.csv.gz")
    if all_metrics:
        pd.concat(all_metrics, ignore_index=True).to_csv(output / "all_metrics.csv", index=False)
    write_dashboard_index(config.markets, config.intervals, output)
    return combined
