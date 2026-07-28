from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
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
                ExtraTreesRegressor(
                    n_estimators=96,
                    max_depth=10,
                    min_samples_leaf=5,
                    max_features=0.75,
                    n_jobs=-1,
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
        values = values / frame["interval_seconds"].iloc[0]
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
        for target, pred_col in zip(target_columns, prediction_columns, strict=True):
            frame[pred_col] = _baseline_prediction(frame, target)
        frame["model_source"] = "baseline"

        for block_start in range(config.min_train_bars, len(frame), config.refit_every):
            # Labels whose future window reaches block_start are not available yet.
            train_stop = block_start - config.horizon_bars
            if train_stop < config.min_train_bars:
                continue
            train = frame.iloc[:train_stop].dropna(subset=target_columns)
            if len(train) < config.min_train_bars:
                continue
            model = _make_model(config.random_state)
            model.fit(train[feature_columns], train[target_columns])
            block_end = min(block_start + config.refit_every, len(frame))
            block_index = frame.index[block_start:block_end]
            prediction = np.asarray(model.predict(frame.loc[block_index, feature_columns]))
            if prediction.ndim == 1:
                prediction = prediction[:, None]
            frame.loc[block_index, prediction_columns] = np.clip(prediction, 0.0, None)
            frame.loc[block_index, "model_source"] = "model"

        up = frame["pred_up_force"].clip(lower=0)
        down = frame["pred_down_force"].clip(lower=0)
        total = up + down
        frame["pred_balance"] = ((up - down) / total.replace(0, np.nan)).fillna(0.0).clip(-1, 1)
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
