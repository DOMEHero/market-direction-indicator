import pandas as pd

from market_direction_indicator.features import FeatureConfig, build_dataset
from market_direction_indicator.schema import normalize_fills, normalize_positions
from market_direction_indicator.synthetic import SyntheticConfig, generate_synthetic_data


def test_targets_are_strictly_future() -> None:
    fills, positions = generate_synthetic_data(
        SyntheticConfig(minutes=260, accounts_per_market=20, seed=7)
    )
    dataset, _, _ = build_dataset(
        normalize_fills(fills),
        normalize_positions(positions),
        FeatureConfig(interval="5min", horizon_bars=1),
    )
    btc = dataset[dataset["market"].eq("BTC")].sort_values("timestamp")
    expected = btc["taker_buy_notional"].shift(-1) / 300.0
    pd.testing.assert_series_equal(
        btc["target_up_force"].reset_index(drop=True),
        expected.reset_index(drop=True),
        check_names=False,
    )
