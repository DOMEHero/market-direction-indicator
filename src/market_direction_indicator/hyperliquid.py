from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import requests

API_URL = "https://api.hyperliquid.xyz/info"
SUPPORTED_INTERVALS = {
    "1m",
    "3m",
    "5m",
    "15m",
    "30m",
    "1h",
    "2h",
    "4h",
    "8h",
    "12h",
    "1d",
    "3d",
    "1w",
    "1M",
}


def download_candles(
    market: str,
    interval: str,
    start: pd.Timestamp,
    end: pd.Timestamp,
    timeout: float = 30.0,
) -> pd.DataFrame:
    if interval not in SUPPORTED_INTERVALS:
        raise ValueError(f"Unsupported Hyperliquid candle interval: {interval}")
    payload = {
        "type": "candleSnapshot",
        "req": {
            "coin": market.upper(),
            "interval": interval,
            "startTime": int(start.timestamp() * 1000),
            "endTime": int(end.timestamp() * 1000),
        },
    }
    response = requests.post(API_URL, json=payload, timeout=timeout)
    response.raise_for_status()
    raw = response.json()
    frame = pd.DataFrame(raw).rename(
        columns={"t": "timestamp", "o": "open", "h": "high", "l": "low", "c": "close", "v": "volume"}
    )
    if frame.empty:
        return frame
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], unit="ms", utc=True)
    for col in ["open", "high", "low", "close", "volume"]:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    frame["market"] = market.upper()
    frame["interval"] = interval
    return frame[["timestamp", "market", "interval", "open", "high", "low", "close", "volume"]]


def parse_node_fills(path: str | Path) -> pd.DataFrame:
    """Parse node `--write-fills --batch-by-block` JSONL output."""
    records: list[dict[str, object]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            block = json.loads(line)
            block_time = block.get("block_time") or block.get("local_time")
            for event in block.get("events", []):
                if isinstance(event, dict):
                    row = dict(event)
                    row.setdefault("timestamp", block_time)
                    records.append(row)
    return pd.DataFrame(records)
