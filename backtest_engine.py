import numpy as np
import pandas as pd

VERSION = "1.0"


def run_backtest(
    df,
    initial_capital=1000000,
    position_fraction=0.5,
    trade_mode="Both",
    roundtrip_slippage=0.0,
    commission_rate=0.0,
    long_interest=0.0,
    short_interest=0.0,
    start_date="2016-12-17",
    end_date="2026-12-17"
):

    if trade_mode not in ["Both", "Long", "Short"]:
        raise ValueError("Invalid trade mode")

    if initial_capital <= 0:
        raise ValueError("Invalid capital")

    if not 0 < position_fraction <= 1:
        raise ValueError("Invalid position fraction")

    if not 0 <= roundtrip_slippage < 1:
        raise ValueError("Invalid slippage")

    if min(
        commission_rate,
        long_interest,
        short_interest
    ) < 0:
        raise ValueError("Invalid cost")

    df = df.copy()
    df["Date"] = pd.to_datetime(df["Date"])

    df = df.sort_values(
        "Date"
    ).reset_index(drop=True)

    df = df[
        (df["Date"] >= pd.Timestamp(start_date))
        & (df["Date"] < pd.Timestamp(end_date))
    ].reset_index(drop=True)

    if len(df) < 2:
        raise ValueError("Insufficient data")

    if df["Date"].duplicated().any():
        raise ValueError("Duplicate dates")

    if not np.isfinite(
        df[["Open", "Close"]]
    ).all().all():
        raise ValueError("Invalid prices")

    if not (df[["Open", "Close"]] > 0).all().all():
        raise ValueError("Nonpositive prices")

    capital = float(initial_capital)

    position = 0
    shares = 0
    entry_price = 0.0
    entry_date = None
    entry_signal_date = None
    entry_commission = 0.0

    pending_target = None
    pending_signal_date = None

    trades = []
    equity_records = []

    slip = roundtrip_slippage / 2

    allow_long = trade_mode in [
        "Both", "Long"
    ]

    allow_short = trade_mode in [
        "Both", "Short"
    ]

    def financing_cost(date):

        if position == 0:
            return 0.0

        days = max(
            (date - entry_date).days,
            0
        )

        rate = (
            long_interest
            if position == 1
            else short_interest
        )

        return (
            shares
            * entry_price
            * rate
            * days / 365
        )

    def close_position(
        date,
        raw_price,
        signal_date,
        reason
    ):

        nonlocal capital
        nonlocal position
        nonlocal shares
        nonlocal entry_price
        nonlocal entry_date
        nonlocal entry_signal_date
        nonlocal entry_commission

        if position == 0:
            return

        exit_price = raw_price * (
            1 - position * slip
        )

        gross_pnl = (
            position
            * shares
            * (exit_price - entry_price)
        )

        exit_commission = (
            shares
            * exit_price
            * commission_rate
        )

        interest = financing_cost(date)

        net_pnl = (
            gross_pnl
            - entry_commission
            - exit_commission
            - interest
        )

        notional = shares * entry_price

        capital += (
            gross_pnl
            - exit_commission
            - interest
        )

        trades.append({
            "direction": (
                "Long"
                if position == 1
                else "Short"
            ),
            "entry_signal_date": entry_signal_date,
            "entry_date": entry_date,
            "exit_signal_date": signal_date,
            "exit_date": date,
            "entry_price": entry_price,
            "exit_price": exit_price,
            "shares": shares,
            "notional": notional,
            "holding_days": (
                date - entry_date
            ).days,
            "gross_pnl": gross_pnl,
            "commission": (
                entry_commission
                + exit_commission
            ),
            "interest": interest,
            "net_pnl": net_pnl,
            "return_pct": (
                net_pnl / notional * 100
            ),
            "capital_after": capital,
            "exit_reason": reason
        })

        position = 0
        shares = 0
        entry_price = 0.0
        entry_date = None
        entry_signal_date = None
        entry_commission = 0.0

    def open_position(
        direction,
        date,
        raw_price,
        signal_date
    ):

        nonlocal capital
        nonlocal position
        nonlocal shares
        nonlocal entry_price
        nonlocal entry_date
        nonlocal entry_signal_date
        nonlocal entry_commission

        if capital <= 0:
            return

        fill_price = raw_price * (
            1 + direction * slip
        )

        budget = (
            capital * position_fraction
        )

        quantity = int(
            budget / (
                fill_price
                * (1 + commission_rate)
            )
        )

        if quantity <= 0:
            return

        position = direction
        shares = quantity
        entry_price = fill_price
        entry_date = date
        entry_signal_date = signal_date

        entry_commission = (
            shares
            * entry_price
            * commission_rate
        )

        capital -= entry_commission

    for i, row in df.iterrows():

        date = row["Date"]
        open_price = float(row["Open"])
        close_price = float(row["Close"])

        # Execute previous day's signal
        # at today's opening price.
        if pending_target is not None:

            target = pending_target

            if position != target:

                if position != 0:

                    reason = (
                        "Reverse"
                        if target != 0
                        else "Hull reversal"
                    )

                    close_position(
                        date,
                        open_price,
                        pending_signal_date,
                        reason
                    )

                if target != 0:

                    open_position(
                        target,
                        date,
                        open_price,
                        pending_signal_date
                    )

            pending_target = None
            pending_signal_date = None

        # Daily mark-to-market equity
        unrealized = 0.0
        accrued_interest = 0.0

        if position != 0:

            unrealized = (
                position
                * shares
                * (close_price - entry_price)
            )

            accrued_interest = (
                financing_cost(date)
            )

        equity = (
            capital
            + unrealized
            - accrued_interest
        )

        equity_records.append({
            "Date": date,
            "Close": close_price,
            "capital": capital,
            "position": position,
            "shares": shares,
            "unrealized_pnl": unrealized,
            "accrued_interest": accrued_interest,
            "equity": equity
        })

        # No order beyond test period
        if i == len(df) - 1:
            continue

        # Signals are evaluated at daily close.
        target = position

        if (
            allow_long
            and bool(row["buy_signal"])
            and position <= 0
        ):

            target = 1

        elif (
            allow_short
            and bool(row["sell_signal"])
            and position >= 0
        ):

            target = -1

        elif (
            position == 1
            and bool(row["exit_long"])
        ):

            target = 0

        elif (
            position == -1
            and bool(row["exit_short"])
        ):

            target = 0

        if target != position:

            pending_target = target
            pending_signal_date = date

    # Open positions remain marked to market.
    # Do not invent an end-of-period fill.
    trade_df = pd.DataFrame(trades)

    equity_df = pd.DataFrame(
        equity_records
    )

    equity_df["peak"] = (
        equity_df["equity"]
        .cummax()
        .clip(lower=initial_capital)
    )

    equity_df["drawdown_pct"] = (
        (
            equity_df["equity"]
            / equity_df["peak"]
        ) - 1
    ) * 100

    final_equity = float(
        equity_df["equity"].iloc[-1]
    )

    total_return = (
        final_equity / initial_capital - 1
    ) * 100

    years = (
        df["Date"].iloc[-1]
        - df["Date"].iloc[0]
    ).days / 365.25

    cagr = (
        (
            final_equity / initial_capital
        ) ** (1 / years) - 1
    ) * 100 if (
        years > 0 and final_equity > 0
    ) else np.nan

    max_dd = abs(
        equity_df["drawdown_pct"].min()
    )

    metrics = {
        "initial_capital": initial_capital,
        "final_equity": final_equity,
        "total_return_pct": total_return,
        "cagr_pct": cagr,
        "max_drawdown_pct": max_dd,
        "closed_trades": len(trade_df),
        "open_position": position,
        "open_shares": shares,
        "exposure_pct": (
            equity_df["position"] != 0
        ).mean() * 100,
        "trade_mode": trade_mode,
        "position_fraction": position_fraction,
        "roundtrip_slippage": roundtrip_slippage,
        "commission_rate": commission_rate,
        "long_interest": long_interest,
        "short_interest": short_interest
    }

    if not trade_df.empty:

        pnl = trade_df["net_pnl"]

        wins = pnl[pnl > 0]
        losses = pnl[pnl < 0]

        gross_profit = wins.sum()
        gross_loss = abs(losses.sum())

        profit_factor = (
            gross_profit / gross_loss
            if gross_loss > 0
            else np.inf
            if gross_profit > 0
            else np.nan
        )

        metrics.update({
            "win_rate_pct": (
                (pnl > 0).mean() * 100
            ),
            "profit_factor": profit_factor,
            "gross_profit": gross_profit,
            "gross_loss": gross_loss,
            "realized_net_pnl": pnl.sum(),
            "expectancy_yen": pnl.mean(),
            "expectancy_pct": (
                trade_df["return_pct"].mean()
            ),
            "average_win": (
                wins.mean()
                if len(wins) else 0
            ),
            "average_loss": (
                losses.mean()
                if len(losses) else 0
            ),
            "average_holding_days": (
                trade_df["holding_days"].mean()
            ),
            "total_commission": (
                trade_df["commission"].sum()
            ),
            "total_interest": (
                trade_df["interest"].sum()
            ),
            "long_trades": int(
                (
                    trade_df["direction"] == "Long"
                ).sum()
            ),
            "short_trades": int(
                (
                    trade_df["direction"] == "Short"
                ).sum()
            ),
            "long_net_pnl": (
                trade_df.loc[
                    trade_df["direction"] == "Long",
                    "net_pnl"
                ].sum()
            ),
            "short_net_pnl": (
                trade_df.loc[
                    trade_df["direction"] == "Short",
                    "net_pnl"
                ].sum()
            )
        })

    else:

        metrics.update({
            "win_rate_pct": np.nan,
            "profit_factor": np.nan,
            "realized_net_pnl": 0.0,
            "expectancy_yen": np.nan,
            "expectancy_pct": np.nan
        })

    return metrics, trade_df, equity_df


if __name__ == "__main__":

    print("Backtest Engine:", VERSION)

    # Deterministic execution test
    test = pd.DataFrame({
        "Date": pd.bdate_range(
            "2020-01-06",
            periods=4
        ),
        "Open": [100, 110, 120, 130],
        "Close": [105, 115, 125, 135],
        "buy_signal": [
            True, False, False, False
        ],
        "sell_signal": [
            False, False, False, False
        ],
        "exit_long": [
            False, False, True, False
        ],
        "exit_short": [
            True, False, False, False
        ]
    })

    metrics, trades, equity = run_backtest(
        test,
        initial_capital=1000000,
        position_fraction=0.5,
        trade_mode="Long"
    )

    assert len(trades) == 1

    assert trades.iloc[0]["entry_price"] == 110

    assert trades.iloc[0]["exit_price"] == 130

    assert trades.iloc[0]["shares"] == 4545

    assert trades.iloc[0]["net_pnl"] == 90900

    assert metrics["final_equity"] == 1090900

    print("Execution test: PASS")

    print(metrics)

    print("Backtest smoke test passed.")
