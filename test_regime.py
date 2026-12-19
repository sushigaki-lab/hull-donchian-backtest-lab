from pathlib import Path
from itertools import product

import numpy as np
import pandas as pd

from indicator_engine import calculate_signals
from backtest_engine import run_backtest
from regime_filter import (
    calculate_regime,
    apply_regime_filter,
    FILTERS
)

VERSION = "1.0"

START = "2016-12-17"
END = "2026-12-17"

INITIAL_CAPITAL = 1000000
POSITION_FRACTION = 0.5

HULL_LENGTHS = [21, 34, 55]
DONCHIAN_LENGTH = 20

RIBBON_MODES = ["Main", "All 10"]
TRADE_MODES = ["Both", "Long", "Short"]

COST_MODELS = [
    ("Zero", 0.0, 0.0, 0.0),
    ("Slip_01", 0.001, 0.0, 0.0),
    ("Slip_02", 0.002, 0.0, 0.0),
    ("Realistic", 0.002, 0.028, 0.011)
]

OUTPUT = Path("regime_test")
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

summary = []
annual_results = []
trade_records = []
signal_records = []

expected = (
    len(HULL_LENGTHS)
    * len(RIBBON_MODES)
    * len(FILTERS)
    * len(TRADE_MODES)
    * len(COST_MODELS)
)

print("Regime Test:", VERSION)
print("Ticker: 6504.T")
print("Expected conditions:", expected)

counter = 0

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

    regime = calculate_regime(signals)

    for filter_name in FILTERS:

        filtered = apply_regime_filter(
            regime,
            filter_name
        )

        period = filtered[
            (filtered["Date"] >= START)
            & (filtered["Date"] < END)
        ]

        raw_buy = int(
            period["raw_buy_signal"].sum()
        )

        raw_sell = int(
            period["raw_sell_signal"].sum()
        )

        blocked_buy = int(
            period["blocked_buy"].sum()
        )

        blocked_sell = int(
            period["blocked_sell"].sum()
        )

        raw_total = raw_buy + raw_sell
        blocked_total = blocked_buy + blocked_sell

        block_rate = (
            blocked_total / raw_total * 100
            if raw_total > 0 else 0
        )

        signal_records.append({
            "hull_length": hull,
            "ribbon_mode": ribbon,
            "filter_name": filter_name,
            "raw_buy": raw_buy,
            "raw_sell": raw_sell,
            "blocked_buy": blocked_buy,
            "blocked_sell": blocked_sell,
            "block_rate_pct": block_rate
        })

        assert filtered["exit_long"].equals(
            regime["exit_long"]
        )

        assert filtered["exit_short"].equals(
            regime["exit_short"]
        )

        for direction, cost in product(
            TRADE_MODES,
            COST_MODELS
        ):

            name, slip, long_rate, short_rate = cost

            label = (
                f"H{hull}_D{DONCHIAN_LENGTH}"
                f"_{ribbon.replace(' ', '')}"
                f"_{filter_name}"
                f"_{direction}_{name}"
            )

            metrics, trades, equity = run_backtest(
                filtered,
                initial_capital=INITIAL_CAPITAL,
                position_fraction=POSITION_FRACTION,
                trade_mode=direction,
                roundtrip_slippage=slip,
                commission_rate=0.0,
                long_interest=long_rate,
                short_interest=short_rate,
                start_date=START,
                end_date=END
            )

            assert np.isfinite(
                equity["equity"]
            ).all()

            metrics.update({
                "ticker": "6504.T",
                "test_id": label,
                "hull_length": hull,
                "donchian_length": DONCHIAN_LENGTH,
                "ribbon_mode": ribbon,
                "filter_name": filter_name,
                "cost_model": name,
                "blocked_buy": blocked_buy,
                "blocked_sell": blocked_sell,
                "block_rate_pct": block_rate
            })

            summary.append(metrics)

            if not trades.empty:

                assert (
                    trades["entry_date"]
                    > trades["entry_signal_date"]
                ).all()

                assert (
                    trades["exit_date"]
                    > trades["exit_signal_date"]
                ).all()

                if name == "Realistic":

                    trades = trades.copy()
                    trades["test_id"] = label

                    trade_records.append(trades)

            if name == "Realistic":

                yearly = (
                    equity.set_index("Date")["equity"]
                    .resample("YE")
                    .last()
                    .dropna()
                )

                previous = yearly.shift(1)
                previous.iloc[0] = INITIAL_CAPITAL

                for date, value in yearly.items():

                    base = previous.loc[date]

                    annual_results.append({
                        "test_id": label,
                        "hull_length": hull,
                        "ribbon_mode": ribbon,
                        "filter_name": filter_name,
                        "trade_mode": direction,
                        "year": date.year,
                        "year_end_equity": value,
                        "annual_pnl": value - base,
                        "annual_return_pct": (
                            (value / base - 1) * 100
                            if base > 0 else np.nan
                        )
                    })

                equity.to_csv(
                    OUTPUT / f"equity_{label}.csv",
                    index=False,
                    encoding="utf-8-sig"
                )

            counter += 1

            if counter % 20 == 0:

                print(
                    f"Progress: {counter}/{expected}"
                )

summary = pd.DataFrame(summary)

assert len(summary) == expected
assert summary["test_id"].is_unique

summary.to_csv(
    OUTPUT / "regime_summary.csv",
    index=False,
    encoding="utf-8-sig"
)

pd.DataFrame(signal_records).to_csv(
    OUTPUT / "signal_filter_summary.csv",
    index=False,
    encoding="utf-8-sig"
)

pd.DataFrame(annual_results).to_csv(
    OUTPUT / "annual_results.csv",
    index=False,
    encoding="utf-8-sig"
)

if trade_records:

    pd.concat(
        trade_records,
        ignore_index=True
    ).to_csv(
        OUTPUT / "realistic_trades.csv",
        index=False,
        encoding="utf-8-sig"
    )

# Compare each filter with its identical
# unfiltered strategy.

keys = [
    "hull_length",
    "donchian_length",
    "ribbon_mode",
    "trade_mode",
    "cost_model"
]

metrics_cols = [
    "total_return_pct",
    "profit_factor",
    "max_drawdown_pct",
    "closed_trades",
    "expectancy_pct"
]

baseline = summary[
    summary["filter_name"] == "None"
][keys + metrics_cols].copy()

baseline = baseline.rename(
    columns={
        c: f"base_{c}"
        for c in metrics_cols
    }
)

comparison = summary.merge(
    baseline,
    on=keys,
    how="left",
    validate="many_to_one"
)

comparison["return_improvement_pp"] = (
    comparison["total_return_pct"]
    - comparison["base_total_return_pct"]
)

comparison["dd_reduction_pp"] = (
    comparison["base_max_drawdown_pct"]
    - comparison["max_drawdown_pct"]
)

comparison["pf_improvement"] = (
    comparison["profit_factor"]
    - comparison["base_profit_factor"]
)

comparison["expectancy_improvement_pp"] = (
    comparison["expectancy_pct"]
    - comparison["base_expectancy_pct"]
)

comparison["trades_removed"] = (
    comparison["base_closed_trades"]
    - comparison["closed_trades"]
)

comparison["trade_retention_pct"] = (
    comparison["closed_trades"]
    / comparison["base_closed_trades"]
    .replace(0, np.nan)
) * 100

comparison.to_csv(
    OUTPUT / "filter_comparison.csv",
    index=False,
    encoding="utf-8-sig"
)

realistic = comparison[
    comparison["cost_model"] == "Realistic"
].copy()

realistic["improved_return_and_dd"] = (
    (realistic["return_improvement_pp"] > 0)
    & (realistic["dd_reduction_pp"] > 0)
)

realistic.to_csv(
    OUTPUT / "realistic_filter_comparison.csv",
    index=False,
    encoding="utf-8-sig"
)

# Filter-level robustness across settings

filtered_only = realistic[
    realistic["filter_name"] != "None"
]

ranking = (
    filtered_only
    .groupby("filter_name")
    .agg(
        conditions=("test_id", "count"),
        median_return_improvement=(
            "return_improvement_pp", "median"
        ),
        median_dd_reduction=(
            "dd_reduction_pp", "median"
        ),
        median_expectancy_improvement=(
            "expectancy_improvement_pp", "median"
        ),
        median_trade_retention=(
            "trade_retention_pct", "median"
        ),
        improved_both_count=(
            "improved_return_and_dd", "sum"
        )
    )
    .reset_index()
)

ranking["improved_both_pct"] = (
    ranking["improved_both_count"]
    / ranking["conditions"]
    * 100
)

ranking = ranking.sort_values(
    [
        "improved_both_pct",
        "median_return_improvement"
    ],
    ascending=False
)

ranking.to_csv(
    OUTPUT / "filter_ranking.csv",
    index=False,
    encoding="utf-8-sig"
)

columns = [
    "hull_length",
    "ribbon_mode",
    "filter_name",
    "trade_mode",
    "total_return_pct",
    "profit_factor",
    "max_drawdown_pct",
    "closed_trades",
    "return_improvement_pp",
    "dd_reduction_pp"
]

print("\n=== FILTER RANKING ===")
print(ranking.to_string(index=False))

print("\n=== TOP 20 REALISTIC RESULTS ===")

print(
    realistic.sort_values(
        "total_return_pct",
        ascending=False
    )[columns].head(20).to_string(index=False)
)

print(f"\nCompleted: {counter}/{expected}")
print("All regime backtests passed.")
