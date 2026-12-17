import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

VERSION = "1.0"

TEST_LIMIT = int(
    os.getenv("TEST_LIMIT", "50")
)

BATCH_SIZE = 100
BATCH_WAIT = 5

END = pd.Timestamp.now(
    tz="Asia/Tokyo"
).normalize().tz_localize(None)

START = END - pd.DateOffset(years=10)
WARMUP_START = START - pd.DateOffset(years=1)

OUTPUT = Path("market_history")
OUTPUT.mkdir(exist_ok=True)

stocks = pd.read_csv(
    "jpx_stocks.csv",
    dtype={"code": str}
)

priority = [
    "6504.T",
    "8035.T",
    "7203.T",
    "8306.T",
    "9744.T"
]

if TEST_LIMIT > 0:

    selected = stocks[
        stocks["ticker"].isin(priority)
    ]

    others = stocks[
        ~stocks["ticker"].isin(priority)
    ]

    sample_size = min(
        max(TEST_LIMIT - len(selected), 0),
        len(others)
    )

    stocks = pd.concat([
        selected,
        others.sample(
            n=sample_size,
            random_state=42
        )
    ])

tickers = stocks["ticker"].tolist()

results = []
errors = []

started = time.time()

print("History Downloader:", VERSION)
print("Target stocks:", len(tickers))
print("Start:", WARMUP_START.date())
print("End:", END.date())


def save_stock(ticker, df):

    required = [
        "Open",
        "High",
        "Low",
        "Close",
        "Adj Close",
        "Volume"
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

    df = df.dropna(
        subset=required
    )

    df.index = pd.to_datetime(df.index)

    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)

    df = df.sort_index()

    df = df[
        ~df.index.duplicated(keep="last")
    ]

    valid = (
        df[[
            "Open",
            "High",
            "Low",
            "Close",
            "Adj Close"
        ]] > 0
    ).all(axis=1)

    valid &= df["Volume"] >= 0

    valid &= (
        df["High"] >=
        df[["Open", "Close", "Low"]].max(axis=1)
    )

    valid &= (
        df["Low"] <=
        df[["Open", "Close", "High"]].min(axis=1)
    )

    removed_rows = int((~valid).sum())

    df = df[valid]

    if df.empty:
        raise ValueError("No valid data")

    df = df.reset_index()

    df = df.rename(
        columns={df.columns[0]: "Date"}
    )

    df["Ticker"] = ticker

    backtest_rows = int(
        (df["Date"] >= START).sum()
    )

    first_date = df["Date"].min()
    last_date = df["Date"].max()

    full_history = (
        first_date <=
        WARMUP_START + pd.Timedelta(days=10)
        and backtest_rows >= 2300
    )

    filename = OUTPUT / f"{ticker}.parquet"

    df.to_parquet(
        filename,
        index=False,
        compression="zstd"
    )

    return {
        "ticker": ticker,
        "status": "OK",
        "first_date": str(first_date.date()),
        "last_date": str(last_date.date()),
        "total_rows": len(df),
        "backtest_rows": backtest_rows,
        "full_history": full_history,
        "removed_rows": removed_rows,
        "size_kb": round(
            filename.stat().st_size / 1024,
            2
        )
    }


for offset in range(
    0, len(tickers), BATCH_SIZE
):

    batch = tickers[
        offset:offset + BATCH_SIZE
    ]

    print(
        f"\nBatch {offset // BATCH_SIZE + 1}"
        f" / {int(np.ceil(len(tickers) / BATCH_SIZE))}"
    )

    print("Downloading:", len(batch))

    try:

        data = yf.download(
            batch,
            start=str(WARMUP_START.date()),
            end=str(END.date()),
            interval="1d",
            group_by="ticker",
            auto_adjust=False,
            actions=True,
            threads=5,
            progress=False,
            timeout=30
        )

    except Exception as e:

        print("Batch error:", str(e))

        for ticker in batch:

            errors.append({
                "ticker": ticker,
                "error": str(e)
            })

        if "rate limit" in str(e).lower():
            break

        continue

    for ticker in batch:

        try:

            if isinstance(
                data.columns,
                pd.MultiIndex
            ):
                df = data[ticker].copy()
            else:
                df = data.copy()

            if df.empty:
                raise ValueError(
                    "Empty history"
                )

            result = save_stock(
                ticker, df
            )

            results.append(result)

        except Exception as e:

            errors.append({
                "ticker": ticker,
                "error": str(e)
            })

    print("Successful:", len(results))
    print("Errors:", len(errors))

    if offset + BATCH_SIZE < len(tickers):

        time.sleep(BATCH_WAIT)


summary = pd.DataFrame(
    results,
    columns=[
        "ticker",
        "status",
        "first_date",
        "last_date",
        "total_rows",
        "backtest_rows",
        "full_history",
        "removed_rows",
        "size_kb"
    ]
)

summary = summary.merge(
    stocks,
    on="ticker",
    how="left"
)

error_df = pd.DataFrame(
    errors,
    columns=["ticker", "error"]
)

summary.to_csv(
    "history_summary.csv",
    index=False,
    encoding="utf-8-sig"
)

error_df.to_csv(
    "history_errors.csv",
    index=False,
    encoding="utf-8-sig"
)

total_size = sum(
    f.stat().st_size
    for f in OUTPUT.glob("*.parquet")
)

print("\n=== FINAL SUMMARY ===")

print("Target:", len(tickers))
print("Successful:", len(summary))
print("Errors:", len(error_df))

print(
    "Not processed:",
    len(tickers) - len(summary) - len(error_df)
)

print(
    "Full history:",
    int(summary["full_history"].sum())
)

print(
    "Total rows:",
    int(summary["total_rows"].sum())
)

print(
    "Storage MB:",
    round(total_size / 1024 / 1024, 2)
)

print(
    "Elapsed seconds:",
    round(time.time() - started, 2)
)

if summary.empty:
    raise RuntimeError(
        "No stock history saved"
    )

print("\nDownload completed.")
