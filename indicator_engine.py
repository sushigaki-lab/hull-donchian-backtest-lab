import math
import numpy as np
import pandas as pd

VERSION = "1.0"

HULL_LENGTHS = [13, 21, 34, 55, 89, 100]
DONCHIAN_LENGTHS = [15, 20, 30, 40, 55]


def wma(series, length):
    """Weighted moving average."""

    if length < 1:
        raise ValueError("Invalid WMA length")

    weights = np.arange(
        1, length + 1,
        dtype=float
    )

    denominator = weights.sum()

    return series.rolling(
        window=length,
        min_periods=length
    ).apply(
        lambda x: np.dot(x, weights) / denominator,
        raw=True
    )


def hma(series, length=55):
    """Hull moving average."""

    if length < 2:
        raise ValueError("Invalid Hull length")

    half_length = length // 2

    sqrt_length = int(
        math.floor(math.sqrt(length) + 0.5)
    )

    raw_hull = (
        2 * wma(series, half_length)
        - wma(series, length)
    )

    return wma(raw_hull, sqrt_length)


def hull_indicator(close, length=55):

    hull = hma(close, length)
    shifted = hull.shift(2)

    valid = hull.notna() & shifted.notna()

    trend = pd.Series(
        0,
        index=close.index,
        dtype="int8"
    )

    trend.loc[
        valid & (hull > shifted)
    ] = 1

    trend.loc[
        valid & (hull <= shifted)
    ] = -1

    previous = trend.shift(1)

    turn_green = (
        (trend == 1)
        & (previous == -1)
    )

    turn_red = (
        (trend == -1)
        & (previous == 1)
    )

    return pd.DataFrame({
        "hull": hull,
        "hull_shifted": shifted,
        "hull_trend": trend,
        "hull_turn_green": turn_green,
        "hull_turn_red": turn_red
    })


def donchian_trend(high, low, close, length=20):

    upper = high.rolling(
        length,
        min_periods=length
    ).max().shift(1)

    lower = low.rolling(
        length,
        min_periods=length
    ).min().shift(1)

    events = np.full(
        len(close),
        np.nan
    )

    valid = (
        upper.notna()
        & lower.notna()
        & close.notna()
    )

    breakout_up = (
        valid & (close > upper)
    ).to_numpy()

    breakout_down = (
        valid & (close < lower)
    ).to_numpy()

    events[breakout_up] = 1
    events[breakout_down] = -1

    trend = pd.Series(
        events,
        index=close.index
    ).ffill().fillna(0).astype("int8")

    return trend


def donchian_ribbon(df, length=20):

    if length < 11:
        raise ValueError(
            "Donchian length must be >= 11"
        )

    ribbon = pd.DataFrame(index=df.index)

    for i in range(10):

        ribbon[f"don_{i}"] = donchian_trend(
            df["High"],
            df["Low"],
            df["Close"],
            length - i
        )

    ribbon["don_main"] = ribbon["don_0"]

    columns = [
        f"don_{i}" for i in range(10)
    ]

    ribbon["don_green_count"] = (
        ribbon[columns] == 1
    ).sum(axis=1)

    ribbon["don_red_count"] = (
        ribbon[columns] == -1
    ).sum(axis=1)

    ribbon["don_all_green"] = (
        ribbon["don_green_count"] == 10
    )

    ribbon["don_all_red"] = (
        ribbon["don_red_count"] == 10
    )

    return ribbon


def calculate_signals(
    df,
    hull_length=55,
    donchian_length=20,
    ribbon_mode="Main"
):

    required = [
        "Date", "Open", "High",
        "Low", "Close", "Volume"
    ]

    missing = [
        c for c in required
        if c not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns: {missing}"
        )

    df = df.copy()

    df["Date"] = pd.to_datetime(df["Date"])

    df = df.sort_values(
        "Date"
    ).reset_index(drop=True)

    if df["Date"].duplicated().any():
        raise ValueError("Duplicate dates")

    if not np.isfinite(
        df[["Open", "High", "Low", "Close"]]
    ).all().all():
        raise ValueError("Invalid prices")

    hull = hull_indicator(
        df["Close"],
        hull_length
    )

    ribbon = donchian_ribbon(
        df,
        donchian_length
    )

    result = pd.concat(
        [df, hull, ribbon],
        axis=1
    )

    if ribbon_mode == "Main":

        don_green = (
            result["don_main"] == 1
        )

        don_red = (
            result["don_main"] == -1
        )

    elif ribbon_mode == "All 10":

        don_green = result["don_all_green"]
        don_red = result["don_all_red"]

    else:
        raise ValueError(
            "Unknown ribbon mode"
        )

    result["buy_signal"] = (
        don_green
        & result["hull_turn_green"]
    )

    result["sell_signal"] = (
        don_red
        & result["hull_turn_red"]
    )

    result["exit_long"] = (
        result["hull_turn_red"]
    )

    result["exit_short"] = (
        result["hull_turn_green"]
    )

    result["hull_length"] = hull_length

    result["donchian_length"] = (
        donchian_length
    )

    result["ribbon_mode"] = ribbon_mode

    return result


if __name__ == "__main__":

    print("Indicator Engine:", VERSION)
    print("Hull lengths:", HULL_LENGTHS)
    print("Donchian lengths:", DONCHIAN_LENGTHS)

    # Synthetic data smoke test
    rng = np.random.default_rng(42)

    close = 100 + np.cumsum(
        rng.normal(0, 1, 500)
    )

    df = pd.DataFrame({
        "Date": pd.bdate_range(
            "2020-01-01",
            periods=500
        ),
        "Open": close,
        "High": close + 1,
        "Low": close - 1,
        "Close": close,
        "Volume": 100000
    })

    result = calculate_signals(
        df,
        hull_length=21,
        donchian_length=20
    )

    assert len(result) == len(df)

    assert not (
        result["buy_signal"]
        & result["sell_signal"]
    ).any()

    print(
        "Buy signals:",
        result["buy_signal"].sum()
    )

    print(
        "Sell signals:",
        result["sell_signal"].sum()
    )

    print(
        "Long exit signals:",
        result["exit_long"].sum()
    )

    print(
        "Short exit signals:",
        result["exit_short"].sum()
    )

    print("Smoke test passed.")
