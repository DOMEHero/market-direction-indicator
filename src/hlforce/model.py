from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from .timeframes import pandas_frequency


@dataclass(frozen=True)
class BacktestConfig:
    min_train_bars: int = 180
    refit_every: int = 60
    horizon_bars: int = 1
    random_state: int = 42


def _make_model(random_state: int) -> Pipeline:
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            (
                "regressor",
                HistGradientBoostingRegressor(
                    loss="squared_error",
                    learning_rate=0.06,
                    max_iter=180,
                    max_leaf_nodes=20,
                    min_samples_leaf=20,
                    l2_regularization=1.0,
                    random_state=random_state,
                ),
            ),
        ]
    )


def _baseline_prediction(frame: pd.DataFrame, target: str) -> pd.Series:
    observed_map = {
        "target_up_force": "taker_buy_notional",
        "target_down_force": "taker_sell_notional",
        "target_long_add_qty": "long_add",
        "target_long_close_qty": "long_close",
        "target_short_add_qty": "short_add",
        "target_short_close_qty": "short_close",
    }
    source = observed_map[target]
    values = frame[source].ewm(span=15, adjust=False).mean().shift(1)
    if target in {"target_up_force", "target_down_force"}:
        interval_seconds = frame["interval_seconds"].iloc[0]
        values = values / interval_seconds
    return values.fillna(0.0)


def walk_forward_predict(
    dataset: pd.DataFrame,
    feature_columns: list[str],
    target_columns: list[str],
    config: BacktestConfig,
    interval: str,
) -> pd.DataFrame:
    outputs: list[pd.DataFrame] = []
    seconds = pd.Timedelta(pandas_frequency(interval)).total_seconds() * config.horizon_bars

    for market, frame in dataset.groupby("market", observed=True):
        frame = frame.sort_values("timestamp").reset_index(drop=True).copy()
        frame["interval_seconds"] = seconds
        prediction_columns = [f"pred_{target.removeprefix('target_')}" for target in target_columns]
        for pred_col in prediction_columns:
            frame[pred_col] = np.nan
        frame["model_source"] = "baseline"

        for target, pred_col in zip(target_columns, prediction_columns, strict=True):
            baseline = _baseline_prediction(frame, target)
            frame[pred_col] = baseline

            last_fit = -config.refit_every
            model: Pipeline | None = None
            for i in range(config.min_train_bars, len(frame)):
                # At prediction time i, labels ending at or after i are unknown.
                train_stop = i - config.horizon_bars
                if train_stop < config.min_train_bars:
                    continue
                if model is None or i - last_fit >= config.refit_every:
                    train = frame.iloc[:train_stop].dropna(subset=[target])
                    if len(train) < config.min_train_bars:
                        continue
                    model = _make_model(config.random_state)
                    model.fit(train[feature_columns], train[target])
                    last_fit = i
                prediction = float(model.predict(frame.loc[[i], feature_columns])[0])
                frame.loc[i, pred_col] = max(prediction, 0.0)
                frame.loc[i, "model_source"] = "model"

        up = frame["pred_up_force"].clip(lower=0)
        down = frame["pred_down_force"].clip(lower=0)
        total = up + down
        frame["pred_balance"] = (up - down) / total.replace(0, np.nan)
        frame["pred_balance"] = frame["pred_balance"].fillna(0.0).clip(-1, 1)
        frame["pred_activity"] = total
        realized_total = frame["target_up_force"] + frame["target_down_force"]
        frame["realized_balance"] = (
            (frame["target_up_force"] - frame["target_down_force"])
            / realized_total.replace(0, np.nan)
        ).fillna(0.0)
        frame["interval"] = interval
        frame["market"] = market
        outputs.append(frame.drop(columns="interval_seconds"))

    return pd.concat(outputs, ignore_index=True)
