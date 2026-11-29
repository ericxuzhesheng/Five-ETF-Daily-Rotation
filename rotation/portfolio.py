"""Long/flat execution, transaction costs and performance measurement."""
import numpy as np
import pandas as pd

from .settings import FEE, HURDLE, START


def simulate(panel, predictions, *, ma20_cash=False):
    daily = panel.merge(predictions, on=["date", "symbol"], how="left", validate="one_to_one")
    daily = daily[daily.next_date >= START]
    quoted = daily.open.notna()
    if (not np.isfinite(daily.loc[quoted, ["score", "atr"]]).all().all()
            or daily.loc[~quoted, "score"].notna().any()):
        raise ValueError("Every quoted ETF needs a finite score and ATR; halted ETFs cannot be scored")
    cash, qty = 1., 0.  # qty is in original listing-share units
    holding = target = None
    stop = take = entry_atr = np.nan
    reason = "ranking"
    signal_date = None
    forced_exit = False
    trades, nav = [], []
    for date, rows in daily.groupby("date", sort=True):
        day = rows.set_index("symbol")
        traded = 0.
        if signal_date is not None:
            opening_equity = cash
            if holding:
                mark = day.at[holding, "open"] * day.at[holding, "units"]
                if pd.isna(mark):
                    mark = day.at[holding, "marked_close"]  # prior available close during halt
                opening_equity += qty * mark
            if holding != target and holding and pd.notna(day.at[holding, "open"]):
                row = day.loc[holding]
                real_qty = qty * row.units
                value = real_qty * row.open
                cash = value * (1 - FEE)
                trades.append((date, signal_date, holding, "sell", row.open, real_qty, value,
                               value * FEE, reason, stop / row.units, take / row.units))
                traded += value
                holding, qty, stop, take = None, 0., np.nan, np.nan
                forced_exit = False
            if holding is None and target and pd.notna(day.at[target, "open"]):
                row = day.loc[target]
                value = cash / (1 + FEE)
                real_qty = value / row.open
                qty = real_qty / row.units
                stop = row.open * row.units - 2 * entry_atr
                take = row.open * row.units + 3 * entry_atr
                trades.append((date, signal_date, target, "buy", row.open, real_qty, value,
                               value * FEE, reason, stop / row.units, take / row.units))
                holding, cash = target, 0.
                traded += value
            equity = cash + (qty * day.at[holding, "marked_close"] if holding else 0.)
        candidates = day.score.dropna()
        reason = "ranking"
        if holding:
            close = day.at[holding, "marked_close"]
            if close <= stop or close >= take or forced_exit:
                reason = "stop" if close <= stop else "take" if close >= take else "pending_exit"
                candidates = candidates.drop(holding, errors="ignore")
                forced_exit = True
        # day is ordered by symbol, so exact ties have a deterministic outcome.
        target = candidates.idxmax() if len(candidates) and candidates.max() > HURDLE else None
        # Bias is dimensionless. Treat rounding noise at an exact SMA touch as flat.
        if ma20_cash and target and day.at[target, "bias"] <= 1e-12:
            target = None
            if not forced_exit:
                reason = "ma20_cash"
        entry_atr = day.at[target, "atr"] if target else np.nan
        if signal_date is not None:
            units = day.at[holding, "units"] if holding else 1.
            nav.append((date, equity, holding or "cash", qty * units, cash, stop / units,
                        take / units, traded / opening_equity, target or "cash", reason))
        signal_date = date
    nav = pd.DataFrame(nav, columns=["date", "nav", "holding", "shares", "cash", "stop", "take",
                                     "gross_turnover", "next_target", "close_reason"])
    trades = pd.DataFrame(trades, columns=["date", "signal_date", "symbol", "side", "price", "shares",
                                           "notional", "commission", "reason", "stop", "take"])
    return nav, trades


def performance(nav, trades, fits):
    series = pd.concat([pd.Series([1.], index=[fits.fit_date.iloc[0]]), nav.set_index("date").nav])
    drawdown = series / series.cummax() - 1
    trough = drawdown.idxmin()
    years = (series.index[-1] - series.index[0]).days / 365.2425
    summary = dict(start=str(nav.date.min().date()), end=str(nav.date.max().date()), sessions=len(nav),
                   final_nav=series.iloc[-1], cagr=series.iloc[-1] ** (1 / years) - 1,
                   max_drawdown=drawdown.min(), peak=str(series.loc[:trough].idxmax().date()),
                   trough=str(trough.date()), annual_gross_turnover=nav.gross_turnover.sum() / years,
                   fills=len(trades), cash_days=int(nav.holding.eq("cash").sum()), fits=len(fits))
    # With all-in fills a buy scales wealth by 1/(1+fee), a sell by 1-fee.
    buys = trades.side.eq("buy").sum()
    sells = trades.side.eq("sell").sum()
    gross_nav = series.iloc[-1] * (1 + FEE) ** buys / (1 - FEE) ** sells
    summary.update(benchmark_nav=nav.benchmark_nav.iloc[-1],
                   benchmark_cagr=nav.benchmark_nav.iloc[-1] ** (1 / years) - 1,
                   commission_drag_cagr=gross_nav ** (1 / years) - 1 - summary["cagr"])
    return summary, series, drawdown
