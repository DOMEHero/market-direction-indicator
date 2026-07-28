import numpy as np
import pandas as pd

from market_direction_indicator.model import BacktestConfig, walk_forward_predict


def test_walk_forward_predictions_are_nonnegative() -> None:
    n = 90
    frame = pd.DataFrame(
        {
            "market": ["BTC"] * n,
            "timestamp": pd.date_range("2026-01-01", periods=n, freq="min", tz="UTC"),
            "feature": np.arange(n, dtype=float),
            "taker_buy_notional": np.arange(n, dtype=float) + 1,
            "taker_sell_notional": np.arange(n, dtype=float) + 2,
            "long_add": np.ones(n),
            "long_close": np.ones(n),
            "short_add": np.ones(n),
            "short_close": np.ones(n),
            "target_up_force": np.arange(n, dtype=float) + 2,
            "target_down_force": np.arange(n, dtype=float) + 3,
            "target_long_add_qty": np.ones(n),
            "target_long_close_qty": np.ones(n),
            "target_short_add_qty": np.ones(n),
            "target_short_close_qty": np.ones(n),
        }
    )
    result = walk_forward_predict(
        frame,
        ["feature"],
        [
            "target_up_force",
            "target_down_force",
            "target_long_add_qty",
            "target_long_close_qty",
            "target_short_add_qty",
            "target_short_close_qty",
        ],
        BacktestConfig(min_train_bars=30, refit_every=10),
        "1min",
    )
    assert (result.filter(regex="^pred_(up_force|down_force|.*_qty)$") >= 0).all().all()
    assert result["pred_balance"].between(-1, 1).all()
