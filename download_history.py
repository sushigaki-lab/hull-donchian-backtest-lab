import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

VERSION = "1.1"

TEST_LIMIT = int(os.getenv("TEST_LIMIT", "50"))
BATCH_SIZE = 100
BATCH_WAIT = 5

# Fixed backtest period
START = pd.Timestamp("2016-12-17")
END = pd.Timestamp("2026-12-17")
WARMUP_START = pd.Timestamp("2015-12-17")
EXPECTED_LAST = pd.Timestamp("2026-12-16")

PRICE_RTOL = 1e-6
PRICE_ATOL = 1e-8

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
    "9744.T",
    "4743.T",
    "7944.T",
    "3676.T"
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
rejected = []
retries = []

started = time.time()

print("History Downloader:", VERSION)
print("Target stocks:", len(tickers))
print("Start:", WARMUP_START.date())
print("End:", END.date())


def save_stock(ticker, df):

    required = [
        "Open", "High", "Low",
        "Close", "Adj Close", "Volume"
    ]

    price_cols = [
        "Open", "High", "Low",
        "Close", "Adj Close"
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

    df.index = pd.to_datetime(df.index)

    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)

    df = df.sort_index()

    # Remove empty rows created by batch alignment
    df = df.dropna(
        subset=required,
        how="all"
    )

    if df.empty:
        raise ValueError("Empty history")

    for col in required:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    reason = pd.Series(
        "",
        index=df.index,
        dtype="object"
    )

    def mark(mask, label):
        reason.loc[mask] = (
            reason.loc[mask] + label + ";"
        )

    mark(
        df.index.duplicated(keep="last"),
        "duplicate_date"
    )

    mark(
        ~np.isfinite(df[required]).all(axis=1),
        "missing_or_nonfinite"
    )

    mark(
        (df[price_cols] <= 0).any(axis=1),
        "nonpositive_price"
    )

    mark(
        df["Volume"] < 0,
        "negative_volume"
    )

    upper = df[
        ["Open", "Close", "Low"]
    ].max(axis=1)

    lower = df[
        ["Open", "Close", "High"]
    ].min(axis=1)

    high_tolerance = (
        PRICE_ATOL
        + PRICE_RTOL * upper.abs()
    )

    low_tolerance = (
        PRICE_ATOL
        + PRICE_RTOL * lower.abs()
    )

    mark(
        df["High"] + high_tolerance < upper,
        "invalid_high"
    )

    mark(
        df["Low"] - low_tolerance > lower,
        "invalid_low"
    )

    invalid = reason != ""

    bad = df.loc[invalid].copy()

    if not bad.empty:

        bad["reason"] = reason.loc[invalid].values
        bad["ticker"] = ticker
        bad["date"] = bad.index

        rejected.extend(
            bad.to_dict("records")
        )

    removed_rows = int(invalid.sum())

    df = df.loc[~invalid].copy()

    if df.empty:
        raise ValueError("No valid data")

    # Correct only minor rounding inconsistencies
    old_high = df["High"].copy()
    old_low = df["Low"].copy()

    df["High"] = df[
        ["High", "Open", "Close", "Low"]
    ].max(axis=1)

    df["Low"] = df[
        ["Low", "Open", "Close"]
    ].min(axis=1)

    corrected_rows = int(
        (
            (df["High"] != old_high)
            | (df["Low"] != old_low)
        ).sum()
    )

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

    stale = last_date < EXPECTED_LAST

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
        "corrected_rows": corrected_rows,
        "stale": stale,
        "quality_ok": (
            removed_rows == 0 and not stale
        ),
        "size_kb": round(
            filename.stat().st_size / 1024,
            2
        )
    }


def retry_stock(ticker, reason):

    print("Retry:", ticker, reason)

    time.sleep(2)

    df = yf.Ticker(ticker).history(
        start=str(WARMUP_START.date()),
        end=str(END.date()),
        interval="1d",
        auto_adjust=False,
        actions=True,
        raise_errors=True
    )

    result = save_stock(ticker, df)

    retries.append({
        "ticker": ticker,
        "reason": reason,
        "result": "OK",
        "removed_rows": result["removed_rows"],
        "stale": result["stale"]
    })

    return result


stop_download = False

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

        result = None
        retry_reason = None

        try:

            if isinstance(
                data.columns,
                pd.MultiIndex
            ):
                df = data[ticker].copy()
            else:
                df = data.copy()

            result = save_stock(ticker, df)

            if (
                result["stale"]
                or result["removed_rows"] > 0
            ):
                retry_reason = "quality_check"

        except Exception as e:

            retry_reason = str(e)

        if retry_reason is not None:

            try:

                result = retry_stock(
                    ticker,
                    retry_reason
                )

            except Exception as e:

                retries.append({
                    "ticker": ticker,
                    "reason": retry_reason,
                    "result": "ERROR",
                    "error": str(e)
                })

                if result is None:
                    errors.append({
                        "ticker": ticker,
                        "error": str(e)
                    })

                if "rate limit" in str(e).lower():
                    stop_download = True

        if result is not None:
            results.append(result)

        if stop_download:
            break

    print("Successful:", len(results))
    print("Errors:", len(errors))

    if stop_download:
        print("Stopped due to rate limit")
        break

    if offset + BATCH_SIZE < len(tickers):
        time.sleep(BATCH_WAIT)


summary = pd.DataFrame(
    results,
    columns=[
        "ticker", "status",
        "first_date", "last_date",
        "total_rows", "backtest_rows",
        "full_history", "removed_rows",
        "corrected_rows", "stale",
        "quality_ok", "size_kb"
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

pd.DataFrame(rejected).to_csv(
    "history_rejected_rows.csv",
    index=False,
    encoding="utf-8-sig"
)

pd.DataFrame(retries).to_csv(
    "history_retries.csv",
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
    "Quality OK:",
    int(summary["quality_ok"].sum())
)

print(
    "Stale stocks:",
    int(summary["stale"].sum())
)

print(
    "Removed rows:",
    int(summary["removed_rows"].sum())
)

print(
    "Corrected rows:",
    int(summary["corrected_rows"].sum())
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
