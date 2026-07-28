from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .timeframes import pandas_frequency
from .transitions import ACTION_COLUMNS, infer_actions


@dataclass(frozen=True)
class FeatureConfig:
    interval: str
    horizon_bars: int = 1
    flow_lookbacks: tuple[int, ...] = (1, 3, 5, 15, 60)
    cost_bins: tuple[float, ...] = (-1e6, -2.0, -0.5, 0.5, 2.0, 1e6)


def _interval_seconds(interval: str) -> float:
    return pd.Timedelta(pandas_frequency(interval)).total_seconds()


def build_fill_bars(fills: pd.DataFrame, interval: str) -> pd.DataFrame:
    fills = infer_actions(fills)
    fills = fills.copy()
    frequency = pandas_frequency(interval)
    fills["bar_time"] = fills["timestamp"].dt.floor(frequency) + pd.Timedelta(frequency)

    aggregations: dict[str, tuple[str, str]] = {
        "open": ("price", "first"),
        "high": ("price", "max"),
        "low": ("price", "min"),
        "close": ("price", "last"),
        "volume": ("size", "sum"),
        "trade_count": ("trade_id", "nunique"),
        "taker_buy_notional": ("taker_buy_notional", "sum"),
        "taker_sell_notional": ("taker_sell_notional", "sum"),
    }
    for action in ACTION_COLUMNS:
        aggregations[action] = (action, "sum")
        aggregations[f"{action}_notional"] = (f"{action}_notional", "sum")

    grouped = (
        fills.groupby(["market", "bar_time"], observed=True)
        .agg(**aggregations)
        .reset_index()
        .rename(columns={"bar_time": "timestamp"})
    )

    completed: list[pd.DataFrame] = []
    zero_cols = [
        "volume",
        "trade_count",
        "taker_buy_notional",
        "taker_sell_notional",
        *ACTION_COLUMNS,
        *[f"{x}_notional" for x in ACTION_COLUMNS],
    ]
    for market, market_frame in grouped.groupby("market", observed=True):
        index = pd.date_range(
            market_frame["timestamp"].min(),
            market_frame["timestamp"].max(),
            freq=frequency,
            tz="UTC",
        )
        market_frame = market_frame.set_index("timestamp").reindex(index)
        market_frame["market"] = market
        market_frame["close"] = market_frame["close"].ffill().bfill()
        for col in ["open", "high", "low"]:
            market_frame[col] = market_frame[col].fillna(market_frame["close"])
        market_frame[zero_cols] = market_frame[zero_cols].fillna(0.0)
        completed.append(market_frame.rename_axis("timestamp").reset_index())
    bars = pd.concat(completed, ignore_index=True)
    bars["log_return"] = bars.groupby("market", observed=True)["close"].transform(
        lambda s: np.log(s).diff()
    )
    bars["volatility"] = bars.groupby("market", observed=True)["log_return"].transform(
        lambda s: s.rolling(60, min_periods=10).std()
    )
    bars["volatility"] = bars["volatility"].replace(0, np.nan).ffill().fillna(0.001)
    return bars.sort_values(["market", "timestamp"]).reset_index(drop=True)


def _hhi(values: pd.Series) -> float:
    total = values.sum()
    if total <= 0:
        return 0.0
    shares = values / total
    return float(np.square(shares).sum())


def _top_share(values: pd.Series, n: int = 10) -> float:
    total = values.sum()
    return float(values.nlargest(n).sum() / total) if total > 0 else 0.0


def build_position_features(
    positions: pd.DataFrame,
    bars: pd.DataFrame,
    cost_bins: tuple[float, ...],
) -> pd.DataFrame:
    if positions.empty:
        return bars[["market", "timestamp"]].copy()

    marks = bars[["market", "timestamp", "close", "volatility"]].copy()
    aligned_snapshots: list[pd.DataFrame] = []
    for market, market_positions in positions.groupby("market", observed=True):
        market_marks = (
            marks[marks["market"].eq(market)]
            .drop(columns="market")
            .sort_values("timestamp")
        )
        current = pd.merge_asof(
            market_positions.sort_values("timestamp"),
            market_marks,
            on="timestamp",
            direction="backward",
            allow_exact_matches=True,
        )
        aligned_snapshots.append(current)
    snapshots = pd.concat(aligned_snapshots, ignore_index=True)
    signed = np.where(snapshots["side"].eq("long"), 1.0, -1.0)
    raw_distance = signed * np.log(snapshots["close"] / snapshots["entry_price"])
    snapshots["cost_distance"] = raw_distance / snapshots["volatility"].clip(lower=1e-6)
    snapshots["position_notional"] = snapshots["size"] * snapshots["close"]
    labels = ["deep_loss", "loss", "near_entry", "profit", "deep_profit"]
    snapshots["cost_bucket"] = pd.cut(
        snapshots["cost_distance"], bins=cost_bins, labels=labels, include_lowest=True
    )

    rows: list[dict[str, float | str | pd.Timestamp]] = []
    for (market, timestamp), snap in snapshots.groupby(["market", "timestamp"], observed=True):
        row: dict[str, float | str | pd.Timestamp] = {"market": market, "timestamp": timestamp}
        for side in ("long", "short"):
            subset = snap[snap["side"].eq(side)]
            notionals = subset["position_notional"]
            row[f"{side}_accounts"] = float(subset["address"].nunique())
            row[f"{side}_size"] = float(subset["size"].sum())
            row[f"{side}_notional"] = float(notionals.sum())
            row[f"{side}_hhi"] = _hhi(notionals)
            row[f"{side}_top10_share"] = _top_share(notionals)
            for label in labels:
                bucket = subset[subset["cost_bucket"].astype(str).eq(label)]
                row[f"{side}_{label}_notional"] = float(bucket["position_notional"].sum())
                row[f"{side}_{label}_accounts"] = float(bucket["address"].nunique())
        rows.append(row)
    position_features = pd.DataFrame(rows).sort_values(["market", "timestamp"])

    aligned: list[pd.DataFrame] = []
    for market, market_bars in bars.groupby("market", observed=True):
        current = position_features[position_features["market"].eq(market)].drop(columns="market")
        merged = pd.merge_asof(
            market_bars[["market", "timestamp"]].sort_values("timestamp"),
            current.sort_values("timestamp"),
            on="timestamp",
            direction="backward",
        )
        aligned.append(merged)
    return pd.concat(aligned, ignore_index=True)


def build_dataset(
    fills: pd.DataFrame,
    positions: pd.DataFrame,
    config: FeatureConfig,
) -> tuple[pd.DataFrame, list[str], list[str]]:
    bars = build_fill_bars(fills, config.interval)
    position_features = build_position_features(positions, bars, config.cost_bins)
    dataset = bars.merge(position_features, on=["market", "timestamp"], how="left")

    flow_columns = [
        "taker_buy_notional",
        "taker_sell_notional",
        *ACTION_COLUMNS,
        *[f"{x}_notional" for x in ACTION_COLUMNS],
        "trade_count",
        "volume",
    ]
    for col in flow_columns:
        for lookback in config.flow_lookbacks:
            dataset[f"{col}_sum_{lookback}"] = dataset.groupby("market", observed=True)[col].transform(
                lambda s, n=lookback: s.rolling(n, min_periods=1).sum()
            )
        dataset[f"{col}_ewm"] = dataset.groupby("market", observed=True)[col].transform(
            lambda s: s.ewm(span=15, adjust=False).mean()
        )

    seconds = _interval_seconds(config.interval) * config.horizon_bars
    target_columns = ["target_up_force", "target_down_force"]
    dataset["target_up_force"] = dataset.groupby("market", observed=True)[
        "taker_buy_notional"
    ].shift(-config.horizon_bars) / seconds
    dataset["target_down_force"] = dataset.groupby("market", observed=True)[
        "taker_sell_notional"
    ].shift(-config.horizon_bars) / seconds
    for action in ACTION_COLUMNS:
        target = f"target_{action}_qty"
        dataset[target] = dataset.groupby("market", observed=True)[action].shift(
            -config.horizon_bars
        )
        target_columns.append(target)

    excluded = {
        "market",
        "timestamp",
        "open",
        "high",
        "low",
        "close",
        *target_columns,
    }
    feature_columns = [
        col
        for col in dataset.columns
        if col not in excluded and pd.api.types.is_numeric_dtype(dataset[col])
    ]
    dataset[feature_columns] = dataset[feature_columns].replace([np.inf, -np.inf], np.nan)
    return dataset, feature_columns, target_columns
