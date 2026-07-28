from __future__ import annotations

from pathlib import Path

import pandas as pd


class DataFormatError(ValueError):
    """Raised when an input file cannot be interpreted."""


def read_table(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    suffixes = "".join(path.suffixes).lower()
    if suffixes.endswith(".parquet"):
        try:
            return pd.read_parquet(path)
        except ImportError as exc:
            raise DataFormatError(
                "Parquet support requires `uv sync --extra parquet` or `pip install pyarrow`."
            ) from exc
    if suffixes.endswith(".csv") or suffixes.endswith(".csv.gz"):
        return pd.read_csv(path)
    if suffixes.endswith(".jsonl") or suffixes.endswith(".jsonl.gz"):
        return pd.read_json(path, lines=True)
    raise DataFormatError(f"Unsupported input format: {path}")


def write_table(frame: pd.DataFrame, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    suffixes = "".join(path.suffixes).lower()
    if suffixes.endswith(".parquet"):
        try:
            frame.to_parquet(path, index=False)
        except ImportError as exc:
            raise DataFormatError(
                "Parquet support requires `uv sync --extra parquet` or `pip install pyarrow`."
            ) from exc
    elif suffixes.endswith(".csv") or suffixes.endswith(".csv.gz"):
        frame.to_csv(path, index=False)
    elif suffixes.endswith(".jsonl") or suffixes.endswith(".jsonl.gz"):
        frame.to_json(path, orient="records", lines=True, date_format="iso")
    else:
        raise DataFormatError(f"Unsupported output format: {path}")
    return path
