"""Reconcile the saved fills against raw prices and independently refit each month."""
import json

import numpy as np
import pandas as pd
from numpy.testing import assert_allclose

from rotation.features import prepare
from rotation.settings import ROOT, START, LISTED, PRICE_FEATURES, FEATURES


def verify(ma20_cash=False):
    root = ROOT / "results"
    portfolio = root / ("ma20_cash" if ma20_cash else "baseline")
    nav = pd.read_csv(portfolio / "nav.csv", parse_dates=["date"]).set_index("date")
    trades = pd.read_csv(portfolio / "trades.csv", parse_dates=["date", "signal_date"])
    pred = pd.read_csv(root / "shared" / "scores.csv", parse_dates=["date", "fit_date"])
    fits = pd.read_csv(root / "shared" / "fits.csv", parse_dates=["fit_date", "first_signal", "last_signal", "last_label_open"])
    p = prepare()
    dates = pd.DatetimeIndex(p.date.unique()).sort_values()
    assert nav.index.equals(dates[dates >= START])
    raw = p.set_index(["date", "symbol"])
    scores = pred.pivot(index="date", columns="symbol", values="score")
    cash, symbol, shares = 1., None, 0.
    stop = take = np.nan
    previous = dates[dates < nav.index.min()][-1]
    executed = trades.groupby("date")
    assert trades.date.isin(nav.index).all()
    expected_keys = raw[(raw.next_date >= START) & raw.open.notna()].index
    assert pred.set_index(["date", "symbol"]).index.sort_values().equals(expected_keys.sort_values())
    assert np.isfinite(pred.score).all()
    assert fits.samples.is_monotonic_increasing
    assert (fits.last_label_open <= fits.fit_date).all()
    assert fits.fit_date.tolist() == list(p[p.next_date >= START].groupby(
        p.next_date.dt.to_period("M")).date.min())

    execution_month = raw.loc[expected_keys, "next_date"].dt.to_period("M")
    required_fit = execution_month.groupby(execution_month).transform(lambda m: m.index.get_level_values("date").min())
    actual_fit = pred.set_index(["date", "symbol"]).fit_date.reindex(expected_keys)
    assert (actual_fit == required_fit).all()

    if ma20_cash:
        quotes = raw[raw.open.notna()].sort_index()
        # Rebuild the 20-session test in integer price ticks, independent of TA-Lib.
        ticks = (1000 * quotes.close * quotes.units).round().astype("int64")
        totals = ticks.groupby(level="symbol").transform(lambda x: x.rolling(20).sum())
        above_ma = 20 * ticks > totals

    first_opens = raw.xs(nav.index[0]).open
    benchmark_shares = (0.2 / 1.0001) / first_opens
    gross_nav = 1.
    for date, record in nav.iterrows():
        previous_symbol = symbol
        if date == pd.Timestamp("2022-01-13"):
            benchmark_shares.loc["sh513100"] *= 5
        if date == pd.Timestamp("2022-01-13") and symbol == "sh513100":
            shares *= 5
            stop /= 5
            take /= 5
        scores_at_close = scores.loc[previous].dropna().copy()
        if symbol:
            previous_row = raw.loc[(previous, symbol)]
            previous_close = previous_row.marked_close / raw.at[(date, symbol), "units"]
            if previous_close <= stop or previous_close >= take:
                scores_at_close = scores_at_close.drop(symbol, errors="ignore")
        eligible = scores_at_close[scores_at_close > .0002]
        desired = eligible.idxmax() if len(eligible) else None
        if ma20_cash and desired and not above_ma.at[(previous, desired)]:
            desired = None
        if previous in nav.index:
            assert nav.at[previous, "next_target"] == (desired or "cash")
        open_nav = cash
        if symbol:
            row = raw.loc[(date, symbol)]
            price = row.open if pd.notna(row.open) else row.marked_close / row.units
            open_nav += shares * price
        gross = 0.
        # Independent fee-free replay: previous close to open in the old asset,
        # then open to close in the asset actually held at today's close.
        if previous_symbol:
            row = raw.loc[(date, previous_symbol)]
            if pd.notna(row.open):
                gross_nav *= row.open * row.units / raw.at[(previous, previous_symbol), "marked_close"]
        if date in executed.groups:
            for fill in executed.get_group(date).itertuples():
                assert fill.signal_date == previous
                row = raw.loc[(date, fill.symbol)]
                assert_allclose(fill.price, row.open)
                gross += fill.notional
                assert_allclose(fill.notional, fill.shares * fill.price)
                assert_allclose(fill.commission, fill.notional * .0001)
                if fill.side == "sell":
                    assert symbol == fill.symbol
                    assert_allclose(shares, fill.shares)
                    assert_allclose([fill.stop, fill.take], [stop, take])
                    cash += fill.notional - fill.commission
                    symbol, shares = None, 0.
                else:
                    assert fill.side == "buy" and symbol is None and fill.symbol == desired
                    symbol, shares = fill.symbol, fill.shares
                    cash -= fill.notional + fill.commission
                    atr = raw.at[(previous, symbol), "atr"] / row.units
                    stop, take = fill.price - 2 * atr, fill.price + 3 * atr
                    assert_allclose([fill.stop, fill.take], [stop, take])
        expected = desired
        if desired and pd.isna(raw.at[(date, desired), "open"]):
            expected = None
        if symbol and pd.isna(raw.at[(date, symbol), "open"]):
            expected = symbol
        assert symbol == expected and record.holding == (symbol or "cash")
        assert_allclose([cash, shares, gross / open_nav], [record.cash, record.shares, record.gross_turnover], atol=1e-11)
        value = cash
        if symbol:
            row = raw.loc[(date, symbol)]
            value += shares * row.marked_close / row.units
            assert_allclose([stop, take], [record["stop"], record["take"]])
            if pd.notna(row.open):
                gross_nav *= row.close / row.open
        quotes = raw.xs(date)
        benchmark = benchmark_shares @ (quotes.marked_close / quotes.units)
        assert_allclose(benchmark, record.benchmark_nav, atol=1e-11)
        assert_allclose(value, record.nav, atol=1e-11)
        previous = date

    summary = json.loads((portfolio / "summary.json").read_text())
    years = (nav.index[-1] - fits.fit_date.iloc[0]).days / 365.2425
    assert_allclose([gross_nav ** (1 / years) - value ** (1 / years), benchmark ** (1 / years) - 1],
                    [summary["commission_drag_cagr"], summary["benchmark_cagr"]], atol=1e-11)
    wealth = np.r_[1., nav.nav]
    assert_allclose([value ** (1 / years) - 1, (wealth / np.maximum.accumulate(wealth) - 1).min(),
                     nav.gross_turnover.sum() / years],
                    [summary["cagr"], summary["max_drawdown"], summary["annual_gross_turnover"]])
    if ma20_cash:
        print(f"Verified the MA20 gate, {len(nav)} daily positions and {len(trades)} fills.")
        return
    # Derive every label directly from exchange session indices and opening quotes.
    opens = p.pivot(index="date", columns="symbol", values="open")
    opens.loc["2022-01-13":, "sh513100"] *= 5
    for symbol in LISTED:
        series = p[p.symbol == symbol].set_index("date")
        assert_allclose(series.y, (opens[symbol].shift(-6) / opens[symbol].shift(-1) - 1).loc[series.index],
                        equal_nan=True)
    for cutoff in fits.fit_date:
        # Independent solution: ETF dummies plus six slopes and six ridge penalty rows.
        last_signal = dates[dates.get_loc(cutoff) - 6]
        train = p[p.date <= last_signal].dropna(subset=FEATURES + ["y"])
        assert train.maturity.max() <= cutoff
        assert len(train) == fits.set_index("fit_date").at[cutoff, "samples"]
        means = train.groupby("symbol")[PRICE_FEATURES].mean()
        std = train.groupby("symbol")[PRICE_FEATURES].std(ddof=0)

        def design(frame):
            z = (frame[PRICE_FEATURES].to_numpy() - means.loc[frame.symbol].to_numpy()) / std.loc[frame.symbol].to_numpy()
            return np.column_stack([z, frame.month_start, *(frame.symbol.eq(s) for s in LISTED)])

        penalty = np.column_stack([np.eye(6), np.zeros((6, len(LISTED)))])
        weights = np.linalg.lstsq(np.vstack([design(train), penalty]), np.r_[train.y, np.zeros(6)], rcond=None)[0]
        test = pred[pred.fit_date == cutoff].merge(p, on=["date", "symbol"], validate="one_to_one")
        assert_allclose(design(test) @ weights, test.score, atol=1e-12)
    print(f"Verified {len(nav)} sessions, {len(trades)} fills, {len(fits)} monthly cutoffs and all monthly ridge refits, benchmark values and commission drag.")


if __name__ == "__main__":
    verify()
    verify(ma20_cash=True)
