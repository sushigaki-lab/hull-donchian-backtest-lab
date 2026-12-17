import yfinance as yf
import pandas as pd
import time
from pathlib import Path

VERSION = "1.0"

STOCKS = {
    "6504.T": "Fuji Electric",
    "8035.T": "Tokyo Electron",
    "7203.T": "Toyota",
    "8306.T": "MUFG",
    "9744.T": "Meitec Group"
}

END = pd.Timestamp.now(
    tz="Asia/Tokyo"
).normalize().tz_localize(None)

START = END - pd.DateOffset(years=10)

# Warm-up period for indicators
WARMUP_START = START - pd.DateOffset(years=1)

output = Path("history_test")
output.mkdir(exist_ok=True)

results = []

started = time.time()

print("History Test Version:", VERSION)
print("Backtest start:", START.date())
print("Backtest end:", END.date())
print("Warm-up start:", WARMUP_START.date())

for ticker, name in STOCKS.items():

    print("\n" + "=" * 50)
    print(ticker, name)

    try:

        df = yf.Ticker(ticker).history(
            start=str(WARMUP_START.date()),
            end=str(END.date()),
            interval="1d",
            auto_adjust=False,
            actions=True
        )

        if df.empty:
            raise ValueError("No data returned")

        if df.index.tz is not None:
            df.index = df.index.tz_localize(None)

        df = df.sort_index()

        required = [
            "Open",
            "High",
            "Low",
            "Close",
            "Adj Close",
            "Volume"
        ]

        missing = [
            col for col in required
            if col not in df.columns
        ]

        if missing:
            raise ValueError(
                f"Missing columns: {missing}"
            )

        duplicate_dates = int(
            df.index.duplicated().sum()
        )

        missing_prices = int(
            df[required].isna().any(axis=1).sum()
        )

        valid_prices = df[
            ["Open", "High", "Low", "Close"]
        ].dropna()

        invalid_prices = int(
            (
                valid_prices <= 0
            ).any(axis=1).sum()
        )

        backtest = df[
            df.index >= START
        ]

        splits = 0
        dividends = 0

        if "Stock Splits" in df.columns:
            splits = int(
                (df["Stock Splits"] != 0).sum()
            )

        if "Dividends" in df.columns:
            dividends = int(
                (df["Dividends"] != 0).sum()
            )

        coverage_ok = (
            df.index[0]
            <= WARMUP_START + pd.Timedelta(days=10)
            and len(backtest) >= 2300
            and duplicate_dates == 0
            and missing_prices == 0
            and invalid_prices == 0
        )

        filename = output / f"{ticker}.csv"

        df.to_csv(
            filename,
            encoding="utf-8-sig"
        )

        result = {
            "ticker": ticker,
            "name": name,
            "status": "OK",
            "first_date": str(
                df.index[0].date()
            ),
            "last_date": str(
                df.index[-1].date()
            ),
            "total_rows": len(df),
            "backtest_rows": len(backtest),
            "duplicate_dates": duplicate_dates,
            "missing_prices": missing_prices,
            "invalid_prices": invalid_prices,
            "split_events": splits,
            "dividend_events": dividends,
            "coverage_ok": coverage_ok,
            "file_size_kb": round(
                filename.stat().st_size / 1024,
                2
            )
        }

        results.append(result)

        for key, value in result.items():
            print(f"{key}: {value}")

    except Exception as e:

        print("ERROR:", str(e))

        results.append({
            "ticker": ticker,
            "name": name,
            "status": "ERROR",
            "error": str(e)
        })

    time.sleep(1)

summary = pd.DataFrame(results)

summary.to_csv(
    "history_test_summary.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n=== TEST SUMMARY ===")

print(summary.to_string(index=False))

success = int(
    (summary["status"] == "OK").sum()
)

print("\nSuccessful:", success, "/", len(STOCKS))

print(
    "Elapsed seconds:",
    round(time.time() - started, 2)
)

if success != len(STOCKS):
    raise RuntimeError(
        "One or more history tests failed"
    )
