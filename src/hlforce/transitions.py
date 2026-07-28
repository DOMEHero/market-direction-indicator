from __future__ import annotations

import numpy as np
import pandas as pd

ACTION_COLUMNS = ["long_add", "long_close", "short_add", "short_close"]


def classify_transition(start: float, end: float) -> dict[str, float]:
    """Decompose a signed-position transition, including reversals."""
    start_long, end_long = max(start, 0.0), max(end, 0.0)
    start_short, end_short = max(-start, 0.0), max(-end, 0.0)
    return {
        "long_add": max(end_long - start_long, 0.0),
        "long_close": max(start_long - end_long, 0.0),
        "short_add": max(end_short - start_short, 0.0),
        "short_close": max(start_short - end_short, 0.0),
    }


def infer_actions(fills: pd.DataFrame) -> pd.DataFrame:
    """Attach action quantities to fills.

    Preferred source is `start_position`. If unavailable, Hyperliquid's `dir`
    field is used. Rows without either source remain unclassified but still
    contribute to aggregate taker-buy/taker-sell force.
    """
    out = fills.copy()
    delta = np.where(out["side"].eq("B"), out["size"], -out["size"])
    out["end_position"] = np.nan
    for col in ACTION_COLUMNS:
        out[col] = 0.0

    has_start = "start_position" in out and out["start_position"].notna().any()
    if has_start:
        mask = out["start_position"].notna()
        out.loc[mask, "end_position"] = out.loc[mask, "start_position"] + delta[mask]
        values = [
            classify_transition(float(a), float(b))
            for a, b in zip(
                out.loc[mask, "start_position"], out.loc[mask, "end_position"], strict=False
            )
        ]
        action_frame = pd.DataFrame(values, index=out.index[mask])
        out.loc[mask, ACTION_COLUMNS] = action_frame[ACTION_COLUMNS]

    unresolved = out[ACTION_COLUMNS].sum(axis=1).eq(0) & out["dir"].astype(str).ne("")
    direction = out.loc[unresolved, "dir"].astype(str).str.lower()
    mappings = {
        "long_add": direction.str.contains("open long|long > long", regex=True),
        "long_close": direction.str.contains("close long", regex=False),
        "short_add": direction.str.contains("open short|short > short", regex=True),
        "short_close": direction.str.contains("close short", regex=False),
    }
    for col, local_mask in mappings.items():
        idx = direction.index[local_mask]
        out.loc[idx, col] = out.loc[idx, "size"]

    out["notional"] = out["size"] * out["price"]
    for col in ACTION_COLUMNS:
        out[f"{col}_notional"] = out[col] * out["price"]
    out["taker_buy_notional"] = np.where(
        out["is_taker"] & out["side"].eq("B"), out["notional"], 0.0
    )
    out["taker_sell_notional"] = np.where(
        out["is_taker"] & out["side"].eq("A"), out["notional"], 0.0
    )
    return out
