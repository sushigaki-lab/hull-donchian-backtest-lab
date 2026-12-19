from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

from indicator_engine import (
    calculate_signals,
    VERSION
)

TICKER = "6504.T"

START = pd.Timestamp("2016-12-17")
END = pd.Timestamp("2026-12-17")
WARMUP_START = "2015-12-17"

HULL_LENGTHS = [21, 34, 55]
DONCHIAN_LENGTH = 20

OUTPUT = Path("indicator_test")
OUTPUT.mkdir(exist_ok=True)

print("Indicator Engine:", VERSION)
print("Ticker:", TICKER)

local_file = Path(
    "market_history/6504.T.parquet"
)

if local_file.exists():

    print("Using saved Parquet data")
    df = pd.read_parquet(local_file)

else:

    print("Downloading Fuji Electric history")

    df = yf.Ticker(TICKER).history(
        start=WARMUP_START,
        end=str(END.date()),
        interval="1d",
        auto_adjust=False,
        actions=True,
        raise_errors=True
    )

    if df.empty:
        raise RuntimeError("No history")

    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)

    df = df.reset_index()

    df = df.rename(
        columns={df.columns[0]: "Date"}
    )

df["Date"] = pd.to_datetime(df["Date"])

df = df.sort_values(
    "Date"
).reset_index(drop=True)

df = df[
    (df["Date"] >= WARMUP_START)
    & (df["Date"] < END)
].reset_index(drop=True)

price_cols = [
    "Open", "High", "Low", "Close"
]

assert not df.empty
assert not df["Date"].duplicated().any()
assert np.isfinite(df[price_cols]).all().all()
assert (df[price_cols] > 0).all().all()

assert (
    df["High"] + 1e-6 * df["High"]
    >= df[["Open", "Close", "Low"]].max(axis=1)
).all()

assert (
    df["Low"] - 1e-6 * df["Low"]
    <= df[["Open", "Close", "High"]].min(axis=1)
).all()

assert df["Date"].max() == pd.Timestamp(
    "2026-12-16"
)

assert df["Date"].min() <= pd.Timestamp(
    "2015-12-27"
)

df.to_csv(
    OUTPUT / "fuji_electric_prices.csv",
    index=False,
    encoding="utf-8-sig"
)

summary = []

for hull_length in HULL_LENGTHS:

    for mode in ["Main", "All 10"]:

        print("\n" + "=" * 50)
        print("Hull:", hull_length)
        print("Donchian:", DONCHIAN_LENGTH)
        print("Mode:", mode)

        result = calculate_signals(
            df,
            hull_length=hull_length,
            donchian_length=DONCHIAN_LENGTH,
            ribbon_mode=mode
        )

        # Next session execution reference
        result["next_date"] = (
            result["Date"].shift(-1)
        )

        result["next_open"] = (
            result["Open"].shift(-1)
        )

        # Prevent simultaneous buy/sell signals
        assert not (
            result["buy_signal"]
            & result["sell_signal"]
        ).any()

        # All 10 must be a subset of Main
        assert (
            ~result["don_all_green"]
            | (result["don_main"] == 1)
        ).all()

        assert (
            ~result["don_all_red"]
            | (result["don_main"] == -1)
        ).all()

        # Look-ahead check:
        # Recalculate using truncated history
        cutoff = len(df) - 100

        truncated = calculate_signals(
            df.iloc[:cutoff].copy(),
            hull_length=hull_length,
            donchian_length=DONCHIAN_LENGTH,
            ribbon_mode=mode
        )

        for col in [
            "hull",
            "hull_trend",
            "don_main",
            "buy_signal",
            "sell_signal",
            "exit_long",
            "exit_short"
        ]:

            np.testing.assert_allclose(
                result[col].iloc[:cutoff].to_numpy(),
                truncated[col].to_numpy(),
                equal_nan=True
            )

        period = result[
            (result["Date"] >= START)
            & (result["Date"] < END)
        ].copy()

        signals = period[
            period["buy_signal"]
            | period["sell_signal"]
        ].copy()

        signals["signal_type"] = np.where(
            signals["buy_signal"],
            "BUY",
            "SELL"
        )

        label = (
            f"H{hull_length}"
            f"_D{DONCHIAN_LENGTH}"
            f"_{mode.replace(' ', '')}"
        )

        period.to_csv(
            OUTPUT / f"daily_{label}.csv",
            index=False,
            encoding="utf-8-sig"
        )

        columns = [
            "Date",
            "signal_type",
            "Close",
            "hull",
            "hull_shifted",
            "don_main",
            "don_green_count",
            "don_red_count",
            "next_date",
            "next_open"
        ]

        signals[columns].to_csv(
            OUTPUT / f"signals_{label}.csv",
            index=False,
            encoding="utf-8-sig"
        )

        summary.append({
            "ticker": TICKER,
            "hull_length": hull_length,
            "donchian_length": DONCHIAN_LENGTH,
            "ribbon_mode": mode,
            "first_date": period["Date"].min(),
            "last_date": period["Date"].max(),
            "daily_rows": len(period),
            "buy_signals": int(
                period["buy_signal"].sum()
            ),
            "sell_signals": int(
                period["sell_signal"].sum()
            ),
            "long_exit_signals": int(
                period["exit_long"].sum()
            ),
            "short_exit_signals": int(
                period["exit_short"].sum()
            ),
            "lookahead_test": "PASS"
        })

        print(
            signals[columns].tail(10)
            .to_string(index=False)
        )

        print("Look-ahead test: PASS")

summary = pd.DataFrame(summary)

summary.to_csv(
    OUTPUT / "indicator_summary.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n=== INDICATOR SUMMARY ===")
print(summary.to_string(index=False))

print("\nAll indicator tests passed.")
