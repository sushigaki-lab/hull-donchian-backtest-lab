import numpy as np
import pandas as pd

from indicator_engine import hma

VERSION = "1.0"

FILTERS = [
    "None",
    "ADX20",
    "ADX25",
    "ADX30",
    "ER02",
    "ER03",
    "ER04",
    "MA100",
    "WeeklyHull",
    "PPP"
]


def rma(series, length):
    """Wilder's moving average."""

    values = series.to_numpy(dtype=float)

    output = np.full(
        len(values), np.nan
    )

    count = 0
    total = 0.0
    previous = np.nan

    for i, value in enumerate(values):

        if not np.isfinite(value):
            continue

        if count < length:

            total += value
            count += 1

            if count == length:
                previous = total / length
                output[i] = previous

        else:

            previous = (
                previous * (length - 1)
                + value
            ) / length

            output[i] = previous

    return pd.Series(
        output,
        index=series.index
    )


def calculate_adx(df, length=14):

    high = df["High"]
    low = df["Low"]
    close = df["Close"]

    up = high.diff()
    down = -low.diff()

    plus_dm = up.where(
        (up > down) & (up > 0),
        0.0
    )

    minus_dm = down.where(
        (down > up) & (down > 0),
        0.0
    )

    plus_dm.iloc[0] = np.nan
    minus_dm.iloc[0] = np.nan

    tr = pd.concat([
        high - low,
        (high - close.shift(1)).abs(),
        (low - close.shift(1)).abs()
    ], axis=1).max(axis=1)

    tr.iloc[0] = np.nan

    atr = rma(tr, length)

    plus_di = (
        100 * rma(plus_dm, length)
        / atr.replace(0, np.nan)
    )

    minus_di = (
        100 * rma(minus_dm, length)
        / atr.replace(0, np.nan)
    )

    plus_di = plus_di.mask(atr == 0, 0)
    minus_di = minus_di.mask(atr == 0, 0)

    denominator = plus_di + minus_di

    dx = (
        100 * (plus_di - minus_di).abs()
        / denominator.replace(0, np.nan)
    )

    dx = dx.mask(denominator == 0, 0)

    adx = rma(dx, length)

    return adx, plus_di, minus_di


def calculate_er(close, length=20):

    direction = (
        close - close.shift(length)
    ).abs()

    volatility = (
        close.diff().abs()
        .rolling(length)
        .sum()
    )

    er = (
        direction
        / volatility.replace(0, np.nan)
    )

    er = er.mask(volatility == 0, 0)

    return er.clip(0, 1)


def weekly_hull_trend(df, length=21):

    daily = df.set_index("Date")

    weekly = (
        daily["Close"]
        .resample("W-FRI")
        .last()
        .dropna()
    )

    weekly_hull = hma(
        weekly, length
    )

    previous = weekly_hull.shift(2)

    valid = (
        weekly_hull.notna()
        & previous.notna()
    )

    trend = pd.Series(
        0,
        index=weekly.index,
        dtype="int8"
    )

    trend.loc[
        valid & (weekly_hull > previous)
    ] = 1

    trend.loc[
        valid & (weekly_hull <= previous)
    ] = -1

    # Use only completed weekly bars.
    # Friday's completed value becomes
    # available from the following Monday.

    trend.index = (
        trend.index
        + pd.Timedelta(days=3)
    )

    aligned = trend.reindex(
        pd.DatetimeIndex(df["Date"]),
        method="ffill"
    ).fillna(0)

    return pd.Series(
        aligned.to_numpy(),
        index=df.index,
        dtype="int8"
    )


def calculate_regime(df):

    df = df.copy()

    df["Date"] = pd.to_datetime(
        df["Date"]
    )

    df = df.sort_values(
        "Date"
    ).reset_index(drop=True)

    if df["Date"].duplicated().any():
        raise ValueError("Duplicate dates")

    df["adx14"], df["plus_di"], df["minus_di"] = (
        calculate_adx(df, 14)
    )

    df["er20"] = calculate_er(
        df["Close"], 20
    )

    for length in [5, 10, 20, 50, 100]:

        df[f"ma{length}"] = (
            df["Close"]
            .rolling(length)
            .mean()
        )

    df["ma100_slope"] = (
        df["ma100"]
        / df["ma100"].shift(5)
        - 1
    ) * 100

    df["weekly_hull_trend"] = (
        weekly_hull_trend(df, 21)
    )

    df["ppp_long"] = (
        (df["ma5"] > df["ma10"])
        & (df["ma10"] > df["ma20"])
        & (df["ma20"] > df["ma50"])
        & (df["ma50"] > df["ma100"])
        & (df["ma100_slope"] >= 0)
    )

    df["ppp_short"] = (
        (df["ma5"] < df["ma10"])
        & (df["ma10"] < df["ma20"])
        & (df["ma20"] < df["ma50"])
        & (df["ma50"] < df["ma100"])
        & (df["ma100_slope"] <= 0)
    )

    return df


def apply_regime_filter(
    df,
    filter_name="None"
):

    if filter_name not in FILTERS:
        raise ValueError("Unknown filter")

    result = df.copy()

    if "adx14" not in result.columns:
        result = calculate_regime(result)

    result["raw_buy_signal"] = (
        result["buy_signal"].copy()
    )

    result["raw_sell_signal"] = (
        result["sell_signal"].copy()
    )

    long_ok = pd.Series(
        True, index=result.index
    )

    short_ok = long_ok.copy()

    if filter_name.startswith("ADX"):

        threshold = float(
            filter_name[3:]
        )

        long_ok = (
            result["adx14"] >= threshold
        )

        short_ok = long_ok.copy()

    elif filter_name.startswith("ER"):

        threshold = (
            int(filter_name[2:]) / 10
        )

        long_ok = (
            result["er20"] >= threshold
        )

        short_ok = long_ok.copy()

    elif filter_name == "MA100":

        long_ok = (
            result["ma100_slope"] > 0
        )

        short_ok = (
            result["ma100_slope"] < 0
        )

    elif filter_name == "WeeklyHull":

        long_ok = (
            result["weekly_hull_trend"] == 1
        )

        short_ok = (
            result["weekly_hull_trend"] == -1
        )

    elif filter_name == "PPP":

        long_ok = result["ppp_long"]

        short_ok = result["ppp_short"]

    result["buy_signal"] = (
        result["raw_buy_signal"]
        & long_ok
    )

    result["sell_signal"] = (
        result["raw_sell_signal"]
        & short_ok
    )

    result["blocked_buy"] = (
        result["raw_buy_signal"]
        & ~result["buy_signal"]
    )

    result["blocked_sell"] = (
        result["raw_sell_signal"]
        & ~result["sell_signal"]
    )

    result["filter_name"] = filter_name

    # Exit signals remain unchanged.

    return result


if __name__ == "__main__":

    print("Regime Filter:", VERSION)

    from indicator_engine import (
        calculate_signals
    )

    rng = np.random.default_rng(42)

    close = 100 + np.cumsum(
        rng.normal(0.05, 1, 800)
    )

    df = pd.DataFrame({
        "Date": pd.bdate_range(
            "2020-01-01",
            periods=800
        ),
        "Open": close,
        "High": close + 1,
        "Low": close - 1,
        "Close": close,
        "Volume": 100000
    })

    signals = calculate_signals(
        df, 21, 20, "Main"
    )

    regime = calculate_regime(signals)

    assert regime["er20"].dropna().between(
        0, 1
    ).all()

    assert regime["adx14"].dropna().between(
        0, 100.000001
    ).all()

    cutoff = len(signals) - 100

    truncated = calculate_regime(
        signals.iloc[:cutoff].copy()
    )

    for col in [
        "adx14",
        "er20",
        "ma100_slope",
        "weekly_hull_trend",
        "ppp_long",
        "ppp_short"
    ]:

        np.testing.assert_allclose(
            regime[col].iloc[:cutoff].to_numpy(),
            truncated[col].to_numpy(),
            equal_nan=True
        )

    print("Look-ahead test: PASS")

    for name in FILTERS:

        filtered = apply_regime_filter(
            regime, name
        )

        assert (
            ~filtered["buy_signal"]
            | regime["buy_signal"]
        ).all()

        assert (
            ~filtered["sell_signal"]
            | regime["sell_signal"]
        ).all()

        assert filtered["exit_long"].equals(
            regime["exit_long"]
        )

        assert filtered["exit_short"].equals(
            regime["exit_short"]
        )

        if name == "None":

            assert filtered["buy_signal"].equals(
                regime["buy_signal"]
            )

            assert filtered["sell_signal"].equals(
                regime["sell_signal"]
            )

        print(
            name,
            "BUY:",
            filtered["buy_signal"].sum(),
            "SELL:",
            filtered["sell_signal"].sum(),
            "Blocked:",
            (
                filtered["blocked_buy"].sum()
                + filtered["blocked_sell"].sum()
            )
        )

    print("All regime filter tests passed.")
