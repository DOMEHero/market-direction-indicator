from __future__ import annotations

import re


def pandas_frequency(interval: str) -> str:
    """Convert exchange-style intervals such as 1m into unambiguous pandas aliases."""
    value = interval.strip()
    match = re.fullmatch(r"(\d+)(m|h|d|w)", value, flags=re.IGNORECASE)
    if not match:
        return value
    amount, unit = match.groups()
    mapping = {"m": "min", "h": "h", "d": "D", "w": "W"}
    return f"{amount}{mapping[unit.lower()]}"
