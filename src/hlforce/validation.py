from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from .timeframes import pandas_frequency
from .transitions import ACTION_COLUMNS, classify_transition


@dataclass(frozen=True)
class ValidationBundle:
    summary: pd.DataFrame
    calibration: pd.DataFrame
    position_targets: pd.DataFrame
    reconciliation: pd.DataFrame


def _safe_wape(actual: pd.Series, predicted: pd.Series) -> float:
    denominator = actual.abs().sum()
    return float((actual - predicted).abs().sum() / denominator) if denominator > 0 else np.nan


def _metrics(actual: pd.Series, predicted: pd.Series) -> dict[str, float]:
    mask = actual.notna() & predicted.notna()
    actual, predicted = actual[mask], predicted[mask]
    if len(actual) == 0:
        return {"mae": np.nan, "rmse": np.nan, "wape": np.nan, "r2": np.nan, "spearman": np.nan}
    return {
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
        "wape": _safe_wape(actual, predicted),
        "r2": float(r2_score(actual, predicted)) if len(actual) > 1 else np.nan,
        "spearman": float(actual.corr(predicted, method="spearman")) if len(actual) > 1 else np.nan,
    }


def build_future_position_targets(
    positions: pd.DataFrame,
    bars: pd.DataFrame,
    interval: str,
    horizon_bars: int,
) -> pd.DataFrame:
    if positions.empty:
        return pd.DataFrame()
    horizon = pd.Timedelta(pandas_frequency(interval)) * horizon_bars
    rows: list[dict[str, float | str | pd.Timestamp]] = []
    for market, market_positions in positions.groupby("market", observed=True):
        times = sorted(market_positions["timestamp"].unique())
        snapshots = {
            timestamp: snap.set_index("address")
            for timestamp, snap in market_positions.groupby("timestamp", observed=True)
        }
        bar_prices = bars[bars["market"].eq(market)].set_index("timestamp")["close"]
        for start_time in times:
            target_time = start_time + horizon
            candidates = [x for x in times if x >= target_time]
            if not candidates:
                continue
            end_time = candidates[0]
            before, after = snapshots[start_time], snapshots[end_time]
            addresses = before.index.union(after.index)
            totals = {action: 0.0 for action in ACTION_COLUMNS}
            for address in addresses:
                if address in before.index:
                    before_row = before.loc[address]
                    start = float(before_row["size"]) * (1.0 if before_row["side"] == "long" else -1.0)
                else:
                    start = 0.0
                if address in after.index:
                    after_row = after.loc[address]
                    end = float(after_row["size"]) * (1.0 if after_row["side"] == "long" else -1.0)
                else:
                    end = 0.0
                transition = classify_transition(start, end)
                for action in ACTION_COLUMNS:
                    totals[action] += transition[action]
            price = float(bar_prices.asof(end_time)) if not bar_prices.empty else np.nan
            row: dict[str, float | str | pd.Timestamp] = {
                "market": market,
                "timestamp": start_time,
                "future_snapshot_time": end_time,
                "future_mark_price": price,
            }
            row.update({f"position_{k}_qty": v for k, v in totals.items()})
            rows.append(row)
    return pd.DataFrame(rows)


def state_reconciliation(
    positions: pd.DataFrame,
    fills_with_actions: pd.DataFrame,
) -> pd.DataFrame:
    """Replay fills between consecutive snapshots and audit the next signed state."""
    if positions.empty:
        return pd.DataFrame()
    rows: list[dict[str, float | str | pd.Timestamp]] = []
    for market, market_positions in positions.groupby("market", observed=True):
        times = pd.DatetimeIndex(sorted(market_positions["timestamp"].unique()))
        if len(times) < 2:
            continue
        signed_positions = market_positions.assign(
            signed_size=np.where(
                market_positions["side"].eq("long"),
                market_positions["size"],
                -market_positions["size"],
            )
        )
        snapshots = {
            timestamp: snap.set_index("address")["signed_size"]
            for timestamp, snap in signed_positions.groupby("timestamp", observed=True)
        }
        market_fills = fills_with_actions[fills_with_actions["market"].eq(market)].copy()
        market_fills["signed_delta"] = np.where(
            market_fills["side"].eq("B"), market_fills["size"], -market_fills["size"]
        )
        # interval index j denotes (times[j], times[j + 1]].
        interval_index = times.searchsorted(
            pd.DatetimeIndex(market_fills["timestamp"]), side="left"
        ) - 1
        market_fills["interval_index"] = interval_index
        valid = market_fills["interval_index"].between(0, len(times) - 2)
        deltas = (
            market_fills.loc[valid]
            .groupby(["interval_index", "address"], observed=True)["signed_delta"]
            .sum()
        )
        for j, (start_time, end_time) in enumerate(zip(times[:-1], times[1:], strict=False)):
            before = snapshots.get(start_time, pd.Series(dtype=float))
            after = snapshots.get(end_time, pd.Series(dtype=float))
            try:
                current_delta = deltas.xs(j, level="interval_index")
            except KeyError:
                current_delta = pd.Series(dtype=float)
            addresses = before.index.union(after.index).union(current_delta.index)
            start_values = before.reindex(addresses, fill_value=0.0)
            end_values = after.reindex(addresses, fill_value=0.0)
            reconstructed = start_values + current_delta.reindex(addresses, fill_value=0.0)
            errors = (reconstructed - end_values).abs().to_numpy()
            rows.append(
                {
                    "market": market,
                    "timestamp": start_time,
                    "next_snapshot_time": end_time,
                    "accounts": len(errors),
                    "mean_abs_position_error": float(np.mean(errors)) if len(errors) else 0.0,
                    "exact_match_share": float(np.mean(errors < 1e-9)) if len(errors) else 1.0,
                }
            )
    return pd.DataFrame(rows)


def validate_predictions(
    predictions: pd.DataFrame,
    positions: pd.DataFrame,
    fills_with_actions: pd.DataFrame,
    interval: str,
    horizon_bars: int,
    deadzone: float = 0.05,
) -> ValidationBundle:
    metric_pairs = {
        "up_force": ("target_up_force", "pred_up_force"),
        "down_force": ("target_down_force", "pred_down_force"),
        **{
            f"{action}_qty": (f"target_{action}_qty", f"pred_{action}_qty")
            for action in ACTION_COLUMNS
        },
        "balance": ("realized_balance", "pred_balance"),
    }
    summary_rows: list[dict[str, float | str]] = []
    for market, frame in predictions.groupby("market", observed=True):
        for metric_name, (actual_col, pred_col) in metric_pairs.items():
            values = _metrics(frame[actual_col], frame[pred_col])
            row: dict[str, float | str] = {"market": market, "interval": interval, "metric": metric_name}
            row.update(values)
            if metric_name == "balance":
                mask = frame["realized_balance"].abs().ge(deadzone)
                if mask.any():
                    row["direction_accuracy"] = float(
                        np.mean(
                            np.sign(frame.loc[mask, "realized_balance"])
                            == np.sign(frame.loc[mask, "pred_balance"])
                        )
                    )
                else:
                    row["direction_accuracy"] = np.nan
            summary_rows.append(row)

    calibration_rows: list[pd.DataFrame] = []
    for market, frame in predictions.groupby("market", observed=True):
        valid = frame.dropna(subset=["pred_balance", "realized_balance"]).copy()
        if len(valid) < 10:
            continue
        ranks = valid["pred_balance"].rank(method="first")
        valid["decile"] = pd.qcut(ranks, 10, labels=False, duplicates="drop") + 1
        calibration = (
            valid.groupby("decile", observed=True)
            .agg(
                observations=("pred_balance", "size"),
                predicted_balance=("pred_balance", "mean"),
                realized_balance=("realized_balance", "mean"),
                realized_up_force=("target_up_force", "mean"),
                realized_down_force=("target_down_force", "mean"),
            )
            .reset_index()
        )
        calibration.insert(0, "market", market)
        calibration.insert(1, "interval", interval)
        calibration_rows.append(calibration)

    position_targets = build_future_position_targets(
        positions, predictions, interval=interval, horizon_bars=horizon_bars
    )
    if not position_targets.empty:
        position_targets = predictions.merge(
            position_targets, on=["market", "timestamp"], how="inner"
        )
        for action in ACTION_COLUMNS:
            position_targets[f"position_{action}_error"] = (
                position_targets[f"pred_{action}_qty"]
                - position_targets[f"position_{action}_qty"]
            )

    reconciliation = state_reconciliation(positions, fills_with_actions)
    return ValidationBundle(
        summary=pd.DataFrame(summary_rows),
        calibration=pd.concat(calibration_rows, ignore_index=True)
        if calibration_rows
        else pd.DataFrame(),
        position_targets=position_targets,
        reconciliation=reconciliation,
    )


def write_validation_report(bundle: ValidationBundle, output_dir: str | Path) -> None:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    bundle.summary.to_csv(output / "metrics.csv", index=False)
    bundle.calibration.to_csv(output / "calibration.csv", index=False)
    bundle.position_targets.to_csv(output / "position_validation.csv", index=False)
    bundle.reconciliation.to_csv(output / "state_reconciliation.csv", index=False)

    compact = bundle.summary.replace({np.nan: None}).to_dict(orient="records")
    (output / "metrics.json").write_text(json.dumps(compact, indent=2), encoding="utf-8")

    lines = [
        "# Post-T validation report",
        "",
        "The model at timestamp T uses only information available at or before T.",
        "Targets are calculated from fills and position snapshots strictly after T.",
        "",
        "## Fill-based validation",
        "",
        bundle.summary.to_markdown(index=False) if not bundle.summary.empty else "No metrics available.",
        "",
        "## Position-state validation",
        "",
        "Predicted action quantities are compared with net transitions between the T snapshot and the first snapshot at or after T + horizon. This is deliberately separate from fill validation: snapshots measure net state change, whereas fills can contain intrahorizon churn.",
        "",
        "## State reconstruction audit",
        "",
        "Fills between consecutive snapshots are replayed and compared with the next observed signed position. Large reconstruction errors indicate missing fills, snapshot timing mismatch, duplicate trades, or incorrect account-side semantics.",
    ]
    (output / "validation_report.md").write_text("\n".join(lines), encoding="utf-8")
