from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SyntheticConfig:
    minutes: int = 720
    accounts_per_market: int = 80
    seed: int = 42


def generate_synthetic_data(config: SyntheticConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(config.seed)
    markets = {"BTC": 65000.0, "ETH": 3500.0, "BNB": 600.0}
    start_time = pd.Timestamp("2026-01-01T00:00:00Z")
    fills: list[dict[str, object]] = []
    snapshots: list[dict[str, object]] = []
    trade_id = 1

    for market, initial_price in markets.items():
        addresses = [f"0x{market.lower()}{i:038x}"[-42:] for i in range(config.accounts_per_market)]
        positions = {address: 0.0 for address in addresses}
        entries = {address: np.nan for address in addresses}
        price = initial_price
        latent = 0.0

        for minute in range(config.minutes):
            timestamp = start_time + pd.Timedelta(minutes=minute)
            latent = 0.93 * latent + rng.normal(0, 0.35)
            price *= float(np.exp(0.0008 * latent + rng.normal(0, 0.0018)))
            events = int(rng.poisson(12) + 3)

            for event in range(events):
                address = addresses[int(rng.integers(0, len(addresses)))]
                start_position = positions[address]
                buy_probability = 1.0 / (1.0 + np.exp(-latent))
                side = "B" if rng.random() < buy_probability else "A"
                direction = 1.0 if side == "B" else -1.0
                size = float(np.exp(rng.normal(-1.7, 0.75)))
                if abs(start_position) > 0 and rng.random() < 0.28:
                    size = min(size, abs(start_position))
                    direction = -np.sign(start_position)
                    side = "B" if direction > 0 else "A"
                end_position = start_position + direction * size
                if abs(end_position) < 1e-10:
                    end_position = 0.0

                fill_price = price * float(np.exp(rng.normal(0, 0.00035)))
                if start_position == 0 or np.sign(start_position) != np.sign(end_position):
                    entries[address] = fill_price if end_position != 0 else np.nan
                elif abs(end_position) > abs(start_position):
                    old_notional = abs(start_position) * entries[address]
                    added_notional = size * fill_price
                    entries[address] = (old_notional + added_notional) / abs(end_position)
                elif end_position == 0:
                    entries[address] = np.nan
                positions[address] = end_position

                fills.append(
                    {
                        "timestamp": timestamp + pd.Timedelta(seconds=int(event * 60 / events)),
                        "market": market,
                        "trade_id": trade_id,
                        "address": address,
                        "side": side,
                        "size": size,
                        "price": fill_price,
                        "is_taker": bool(rng.random() < 0.72),
                        "start_position": start_position,
                    }
                )
                trade_id += 1

            for address in addresses:
                signed_position = positions[address]
                if signed_position == 0:
                    continue
                snapshots.append(
                    {
                        "timestamp": timestamp + pd.Timedelta(minutes=1),
                        "market": market,
                        "address": address,
                        "side": "long" if signed_position > 0 else "short",
                        "size": abs(signed_position),
                        "entry_price": float(entries[address]),
                    }
                )

    return pd.DataFrame(fills), pd.DataFrame(snapshots)
