"""Reconcile the saved fills against raw prices and independently refit selected months."""
import numpy as np
import pandas as pd
from numpy.testing import assert_allclose

from backtest import ROOT, LISTED, PRICE_FEATURES, FEATURES, prepare


def main():
    root = ROOT / "results"
    nav = pd.read_csv(root / "nav.csv", parse_dates=["date"]).set_index("date")
    trades = pd.read_csv(root / "trades.csv", parse_dates=["date", "signal_date"])
    pred = pd.read_csv(root / "scores.csv", parse_dates=["date", "fit_date"])
    fits = pd.read_csv(root / "fits.csv", parse_dates=["fit_date", "first_signal", "last_signal", "last_label_open"])
    p = prepare()
    dates = pd.DatetimeIndex(p.date.unique()).sort_values()
    assert nav.index.equals(dates[dates >= "2016-01-01"])
    raw = p.set_index(["date", "symbol"])
    scores = pred.pivot(index="date", columns="symbol", values="score")
    cash, symbol, shares = 1., None, 0.
    stop = take = np.nan
    previous = dates[dates < nav.index.min()][-1]
    executed = trades.groupby("date")
    assert trades.date.isin(nav.index).all()
    assert not pred.duplicated(["date", "symbol"]).any()
    assert fits.samples.is_monotonic_increasing
    assert (fits.last_label_open <= fits.fit_date).all()
    assert fits.fit_date.tolist() == list(p[p.next_date >= "2016-01-01"].groupby(
        p.next_date.dt.to_period("M")).date.min())

    for date, record in nav.iterrows():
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
        if previous in nav.index:
            assert nav.at[previous, "next_target"] == (desired or "cash")
        open_nav = cash
        if symbol:
            row = raw.loc[(date, symbol)]
            price = row.open if pd.notna(row.open) else row.marked_close / row.units
            open_nav += shares * price
        gross = 0.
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
        assert_allclose(value, record.nav, atol=1e-11)
        previous = date

    # Derive every label directly from exchange session indices and opening quotes.
    opens = p.pivot(index="date", columns="symbol", values="open")
    opens.loc["2022-01-13":, "sh513100"] *= 5
    for symbol in LISTED:
        series = p[p.symbol == symbol].set_index("date")
        assert_allclose(series.y, (opens[symbol].shift(-6) / opens[symbol].shift(-1) - 1).loc[series.index],
                        equal_nan=True)
    for cutoff in fits.fit_date.iloc[[0, len(fits) // 2, -1]]:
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
    print(f"Verified {len(nav)} sessions, {len(trades)} fills, {len(fits)} monthly cutoffs and three independent ridge refits.")


if __name__ == "__main__":
    main()

