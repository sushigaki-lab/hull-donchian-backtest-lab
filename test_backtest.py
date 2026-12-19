from pathlib import Path
from itertools import product

import numpy as np
import pandas as pd

from indicator_engine import calculate_signals
from backtest_engine import run_backtest

VERSION = "1.0"

INITIAL_CAPITAL = 1000000
POSITION_FRACTION = 0.5

START = "2016-12-17"
END = "2026-12-17"

HULL_LENGTHS = [21, 34, 55]
DONCHIAN_LENGTH = 20

RIBBON_MODES = ["Main", "All 10"]
TRADE_MODES = ["Both", "Long", "Short"]

COST_MODELS = [
    {
        "name": "Zero",
        "slippage": 0.0,
        "long_interest": 0.0,
        "short_interest": 0.0
    },
    {
        "name": "Slip_01",
        "slippage": 0.001,
        "long_interest": 0.0,
        "short_interest": 0.0
    },
    {
        "name": "Slip_02",
        "slippage": 0.002,
        "long_interest": 0.0,
        "short_interest": 0.0
    },
    {
        "name": "Realistic",
        "slippage": 0.002,
        "long_interest": 0.028,
        "short_interest": 0.011
    }
]

OUTPUT = Path("backtest_test")
OUTPUT.mkdir(exist_ok=True)

PRICE_FILE = Path(
    "indicator_test/fuji_electric_prices.csv"
)

if not PRICE_FILE.exists():
    raise FileNotFoundError(
        "Run test_indicators.py first"
    )

df = pd.read_csv(
    PRICE_FILE,
    parse_dates=["Date"]
)

df = df.sort_values(
    "Date"
).reset_index(drop=True)

print("Backtest Test:", VERSION)
print("Ticker: 6504.T")
print("Price rows:", len(df))

summary = []

for hull, ribbon in product(
    HULL_LENGTHS,
    RIBBON_MODES
):

    signals = calculate_signals(
        df,
        hull_length=hull,
        donchian_length=DONCHIAN_LENGTH,
        ribbon_mode=ribbon
    )

    for direction, cost in product(
        TRADE_MODES,
        COST_MODELS
    ):

        label = (
            f"H{hull}"
            f"_D{DONCHIAN_LENGTH}"
            f"_{ribbon.replace(' ', '')}"
            f"_{direction}"
            f"_{cost['name']}"
        )

        print("\nRunning:", label)

        metrics, trades, equity = run_backtest(
            signals,
            initial_capital=INITIAL_CAPITAL,
            position_fraction=POSITION_FRACTION,
            trade_mode=direction,
            roundtrip_slippage=cost["slippage"],
            commission_rate=0.0,
            long_interest=cost["long_interest"],
            short_interest=cost["short_interest"],
            start_date=START,
            end_date=END
        )

        metrics.update({
            "ticker": "6504.T",
            "hull_length": hull,
            "donchian_length": DONCHIAN_LENGTH,
            "ribbon_mode": ribbon,
            "cost_model": cost["name"],
            "test_id": label
        })

        if not trades.empty:

            assert (
                trades["entry_date"]
                > trades["entry_signal_date"]
            ).all()

            assert (
                trades["exit_date"]
                > trades["exit_signal_date"]
            ).all()

            assert (
                trades["exit_date"]
                >= trades["entry_date"]
            ).all()

            assert (
                trades["shares"] > 0
            ).all()

        assert np.isfinite(
            equity["equity"]
        ).all()

        trades.to_csv(
            OUTPUT / f"trades_{label}.csv",
            index=False,
            encoding="utf-8-sig"
        )

        equity.to_csv(
            OUTPUT / f"equity_{label}.csv",
            index=False,
            encoding="utf-8-sig"
        )

        summary.append(metrics)

        print(
            "Return:",
            round(
                metrics["total_return_pct"],
                2
            ),
            "%"
        )

        print(
            "PF:",
            round(
                metrics["profit_factor"],
                3
            )
        )

        print(
            "Max DD:",
            round(
                metrics["max_drawdown_pct"],
                2
            ),
            "%"
        )

        print(
            "Closed trades:",
            metrics["closed_trades"]
        )

summary = pd.DataFrame(summary)

expected = (
    len(HULL_LENGTHS)
    * len(RIBBON_MODES)
    * len(TRADE_MODES)
    * len(COST_MODELS)
)

assert len(summary) == expected

summary = summary.sort_values(
    "total_return_pct",
    ascending=False
)

summary.to_csv(
    OUTPUT / "backtest_summary.csv",
    index=False,
    encoding="utf-8-sig"
)

columns = [
    "hull_length",
    "ribbon_mode",
    "trade_mode",
    "cost_model",
    "total_return_pct",
    "cagr_pct",
    "profit_factor",
    "max_drawdown_pct",
    "win_rate_pct",
    "closed_trades",
    "expectancy_pct"
]

zero = summary[
    summary["cost_model"] == "Zero"
].copy()

realistic = summary[
    summary["cost_model"] == "Realistic"
].copy()

zero.to_csv(
    OUTPUT / "zero_cost_summary.csv",
    index=False,
    encoding="utf-8-sig"
)

realistic.to_csv(
    OUTPUT / "realistic_cost_summary.csv",
    index=False,
    encoding="utf-8-sig"
)

# Compare identical strategies across costs
cost_comparison = summary.pivot(
    index=[
        "hull_length",
        "ribbon_mode",
        "trade_mode"
    ],
    columns="cost_model",
    values="total_return_pct"
).reset_index()

cost_comparison["cost_impact_pp"] = (
    cost_comparison["Zero"]
    - cost_comparison["Realistic"]
)

cost_comparison.to_csv(
    OUTPUT / "cost_comparison.csv",
    index=False,
    encoding="utf-8-sig"
)

# Buy-and-hold reference
period = df[
    (df["Date"] >= pd.Timestamp(START))
    & (df["Date"] < pd.Timestamp(END))
]

first_open = float(
    period["Open"].iloc[0]
)

last_close = float(
    period["Close"].iloc[-1]
)

buy_hold = pd.DataFrame([{
    "ticker": "6504.T",
    "first_date": period["Date"].iloc[0],
    "last_date": period["Date"].iloc[-1],
    "first_open": first_open,
    "last_close": last_close,
    "buy_hold_return_pct": (
        last_close / first_open - 1
    ) * 100
}])

buy_hold.to_csv(
    OUTPUT / "buy_hold_reference.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n=== ZERO COST RESULTS ===")
print(zero[columns].to_string(index=False))

print("\n=== REALISTIC COST RESULTS ===")
print(
    realistic[columns].to_string(
        index=False
    )
)

print("\n=== COST COMPARISON ===")
print(
    cost_comparison.to_string(
        index=False
    )
)

print("\n=== BUY AND HOLD ===")
print(buy_hold.to_string(index=False))

print("\nCompleted:", len(summary), "/", expected)

print("All backtest tests passed.")
