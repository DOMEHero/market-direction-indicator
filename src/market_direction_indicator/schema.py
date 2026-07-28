from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd


FILL_REQUIRED = {"timestamp", "market", "trade_id", "address", "side", "size", "price"}
POSITION_REQUIRED = {"timestamp", "market", "address", "side", "size", "entry_price"}


def _require(frame: pd.DataFrame, required: Iterable[str], name: str) -> None:
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise ValueError(f"{name} is missing required columns: {', '.join(missing)}")


def _utc_timestamp(series: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series):
        finite = pd.to_numeric(series, errors="coerce")
        magnitude = finite.dropna().abs().median() if finite.notna().any() else 0
        unit = "ms" if magnitude > 10_000_000_000 else "s"
        return pd.to_datetime(finite, unit=unit, utc=True)
    return pd.to_datetime(series, utc=True, errors="coerce")


def normalize_fills(frame: pd.DataFrame) -> pd.DataFrame:
    aliases = {
        "coin": "market",
        "tid": "trade_id",
        "time": "timestamp",
        "user": "address",
        "sz": "size",
        "px": "price",
        "crossed": "is_taker",
        "startPosition": "start_position",
    }
    out = frame.rename(columns={k: v for k, v in aliases.items() if k in frame.columns}).copy()
    _require(out, FILL_REQUIRED, "fills")
    out["timestamp"] = _utc_timestamp(out["timestamp"])
    out["market"] = out["market"].astype(str).str.upper()
    out["address"] = out["address"].astype(str).str.lower()
    out["side"] = out["side"].astype(str).str.upper()
    out["size"] = pd.to_numeric(out["size"], errors="coerce").abs()
    out["price"] = pd.to_numeric(out["price"], errors="coerce")
    if "is_taker" not in out:
        out["is_taker"] = True
    out["is_taker"] = out["is_taker"].fillna(False).astype(bool)
    if "start_position" in out:
        out["start_position"] = pd.to_numeric(out["start_position"], errors="coerce")
    if "dir" not in out:
        out["dir"] = ""
    out = out.dropna(subset=["timestamp", "size", "price"])
    out = out[out["side"].isin(["A", "B"])]
    return out.sort_values(["market", "timestamp", "trade_id", "address"]).reset_index(drop=True)


def normalize_positions(frame: pd.DataFrame) -> pd.DataFrame:
    aliases = {
        "coin": "market",
        "time": "timestamp",
        "user": "address",
        "entryPx": "entry_price",
        "szi": "signed_size",
    }
    out = frame.rename(columns={k: v for k, v in aliases.items() if k in frame.columns}).copy()
    if "signed_size" in out and ("side" not in out or "size" not in out):
        signed = pd.to_numeric(out["signed_size"], errors="coerce")
        out["side"] = np.where(signed >= 0, "long", "short")
        out["size"] = signed.abs()
    _require(out, POSITION_REQUIRED, "positions")
    out["timestamp"] = _utc_timestamp(out["timestamp"])
    out["market"] = out["market"].astype(str).str.upper()
    out["address"] = out["address"].astype(str).str.lower()
    out["side"] = out["side"].astype(str).str.lower()
    out["size"] = pd.to_numeric(out["size"], errors="coerce").abs()
    out["entry_price"] = pd.to_numeric(out["entry_price"], errors="coerce")
    out = out.dropna(subset=["timestamp", "size", "entry_price"])
    out = out[(out["size"] > 0) & out["side"].isin(["long", "short"])]
    return out.sort_values(["market", "timestamp", "address"]).reset_index(drop=True)
