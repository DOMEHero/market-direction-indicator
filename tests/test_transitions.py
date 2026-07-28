from market_direction_indicator.transitions import classify_transition


def test_short_to_long_reversal_is_split() -> None:
    result = classify_transition(-10.0, 4.0)
    assert result == {
        "long_add": 4.0,
        "long_close": 0.0,
        "short_add": 0.0,
        "short_close": 10.0,
    }


def test_long_reduction() -> None:
    result = classify_transition(8.0, 3.0)
    assert result["long_close"] == 5.0
    assert sum(result.values()) == 5.0
