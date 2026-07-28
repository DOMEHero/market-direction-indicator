# Model specification

## Force definition

At timestamp T and horizon H:

- **Upward force** is expected taker-buy notional per second during `(T, T+H]`.
- **Downward force** is expected taker-sell notional per second during `(T, T+H]`.

The relative balance is

```text
(upward_force - downward_force) / (upward_force + downward_force)
```

The model also predicts the next-window quantities of:

- long opening/adding;
- long reducing/closing;
- short opening/adding;
- short reducing/closing.

## Inputs available at T

1. Recent fill flow and action decomposition.
2. Current full-market positions, account counts and notionals.
3. Entry-cost distance normalized by trailing volatility.
4. Concentration measures including HHI and top-10 share.
5. Rolling and exponentially weighted flow features.

## No-lookahead rule

For a prediction at row `i`, training stops before `i - horizon_bars`. Therefore every training label has fully elapsed before the prediction timestamp.

## Validation

Validation uses future data in three independent ways:

1. **Future fills:** predicted upward/downward intensity versus realized taker-buy/taker-sell notional.
2. **Future position states:** predicted action quantities versus net account-level position transitions between snapshots.
3. **State reconstruction audit:** replay fills from one snapshot and compare the reconstructed state with the next snapshot.

This avoids treating future price direction as the primary label.
