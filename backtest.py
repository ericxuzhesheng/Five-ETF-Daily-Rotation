"""Daily long/flat rotation. Run against the bundled AKShare market snapshot."""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import talib
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parent
LISTED = {"sh513100": "2013-05-15", "sh518880": "2013-07-29", "sh510300": "2012-05-28",
          "sh511010": "2013-03-25", "sz159915": "2011-12-09"}
HALTS = {"sh513100": ["2022-01-13"], "sz159915": ["2021-02-08"]}
PRICE_FEATURES = ["momentum", "reversal", "trend", "rsi", "bias"]
FEATURES = PRICE_FEATURES + ["month_start"]
FEE = 0.0001
HURDLE = 0.0002
START = pd.Timestamp("2014-01-01")


def prepare():
    bars = pd.read_csv(ROOT / "data/bars.csv", parse_dates=["date"])
    cal = pd.DatetimeIndex(pd.read_csv(ROOT / "data/calendar.csv", parse_dates=["date"]).date)
    return build_panel(bars, cal)


def build_panel(bars, cal):
    if not cal.is_unique or not cal.is_monotonic_increasing or set(bars.symbol) != set(LISTED):
        raise ValueError("Unexpected calendar or universe")
    end = bars.date.max()
    if cal[-1] <= end:
        raise ValueError("Next session required to score final close")
    dates = cal[cal <= end]
    next_date = pd.Series(cal, index=cal).shift(-1)
    maturity = pd.Series(dates, index=dates).shift(-6)
    frames = []
    for symbol, listed in LISTED.items():
        b = bars[bars.symbol == symbol].set_index("date").sort_index().copy()
        expected = dates[dates >= listed].difference(pd.to_datetime(HALTS.get(symbol, [])))
        if not b.index.equals(expected):
            raise ValueError(f"Unexpected missing, duplicate or extra bars for {symbol}")
        values = b[["open", "high", "low", "close", "volume"]]
        if (not np.isfinite(values).all().all() or (values <= 0).any().any()
                or (b.low > b[["open", "close"]].min(axis=1)).any()
                or (b.high < b[["open", "close"]].max(axis=1)).any()):
            raise ValueError(f"Invalid OHLCV for {symbol}")

        # Constant listing-share units for features and inventory valuation.
        units = pd.Series(1., index=dates)
        if symbol == "sh513100":
            units.loc["2022-01-13":] = 5.
        c = b.close * units.loc[b.index]
        h = b.high * units.loc[b.index]
        low = b.low * units.loc[b.index]
        sma20 = talib.SMA(c, 20)
        b["momentum"] = c.shift(5) / c.shift(20) - 1
        b["reversal"] = 1 - c / c.shift(5)
        b["trend"] = sma20 / talib.SMA(c, 60) - 1
        b["rsi"] = talib.RSI(c, 14)
        b["bias"] = c / sma20 - 1
        b["atr"] = talib.ATR(h, low, c, 14)
        b = b.reindex(dates[dates >= listed])
        b["symbol"] = symbol
        b["units"] = units
        b["marked_close"] = c.reindex(b.index).ffill()
        b["month_start"] = (next_date.dt.month != next_date.index.month).astype(float)
        econ_open = b.open * b.units
        b["y"] = econ_open.shift(-6) / econ_open.shift(-1) - 1
        b["maturity"] = maturity
        b["next_date"] = next_date
        frames.append(b)
    return pd.concat(frames).reset_index().sort_values(["date", "symbol"])


def scores(panel):
    sample = panel.dropna(subset=FEATURES + ["y", "maturity"])
    live = panel[panel.next_date >= START].dropna(subset=FEATURES).copy()
    scored, fits = [], []
    # Group by execution month. Its first signal is the preceding month's final close.
    for _, block in live.groupby(live.next_date.dt.to_period("M"), sort=True):
        asof = block.date.min()
        train = sample[sample.maturity <= asof]
        groups = train.groupby("symbol")
        mu = groups[FEATURES].mean()
        sigma = groups[PRICE_FEATURES].std(ddof=0)
        if set(mu.index) != set(LISTED) or not np.isfinite(sigma).all().all() or (sigma <= 0).any().any():
            raise ValueError(f"Invalid training history at {asof}")
        scale = sigma.assign(month_start=1.)[FEATURES]
        ybar = groups.y.mean()

        def centered(rows):
            syms = rows.symbol
            return (rows[FEATURES].to_numpy() - mu.loc[syms].to_numpy()) / scale.loc[syms].to_numpy()

        # Within-ETF centering exactly absorbs five unpenalized ETF intercepts.
        model = Ridge(alpha=1., fit_intercept=False, solver="svd")
        model.fit(centered(train), train.y.to_numpy() - train.symbol.map(ybar).to_numpy())
        block = block.copy()
        block["score"] = model.predict(centered(block)) + block.symbol.map(ybar).to_numpy()
        block["fit_date"] = asof
        scored.append(block[["date", "symbol", "fit_date", "score"]])
        fits.append(dict(fit_date=asof, first_signal=train.date.min(), last_signal=train.date.max(),
                         last_label_open=train.maturity.max(), samples=len(train)))
    return pd.concat(scored), pd.DataFrame(fits)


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


def main():
    panel = prepare()
    predictions, fits = scores(panel)
    nav, trades = simulate(panel, predictions)
    # Buy the five ETFs in equal amounts at the first executable open and hold.
    first = panel[panel.date == nav.date.iloc[0]].set_index("symbol")
    allocation = 1 / (len(LISTED) * (1 + FEE) * first.open * first.units)
    closes = panel.pivot(index="date", columns="symbol", values="marked_close").loc[nav.date]
    if allocation.isna().any() or closes.isna().any().any():
        raise ValueError("Benchmark requires executable first opens and complete valuations")
    nav["benchmark_nav"] = (closes @ allocation).to_numpy()
    result = ROOT / "results"
    result.mkdir(exist_ok=True)
    for name, frame in [("nav", nav), ("trades", trades), ("scores", predictions), ("fits", fits)]:
        frame.to_csv(result / f"{name}.csv", index=False)
    summary, series, drawdown = performance(nav, trades, fits)
    output = json.dumps(summary, indent=2)
    (result / "summary.json").write_text(output + "\n", encoding="utf-8")
    print(output)
    fig, (ax, dd) = plt.subplots(2, 1, sharex=True, figsize=(10, 5.8),
                                 height_ratios=[3, 1], layout="constrained")
    ax.plot(series.index, series, color="#17645b", label="Rotation")
    benchmark = pd.Series([1., *nav.benchmark_nav], index=series.index)
    ax.plot(benchmark.index, benchmark, color="#67758a", linewidth=1.3, label="Equal-weight buy and hold")
    ax.legend(loc="upper left", frameon=False)
    ax.set(title="Five-ETF rotation | Net of commissions", ylabel="NAV (initial = 1)")
    dd.fill_between(drawdown.index, drawdown * 100, 0, color="#ae5839", alpha=0.75)
    dd.set(ylabel="Drawdown (%)")
    for axis in (ax, dd):
        axis.grid(axis="y", alpha=0.2)
    fig.savefig(result / "nav.png", dpi=160)
    plt.close(fig)

    risk_nav, risk_trades = simulate(panel, predictions, ma20_cash=True)
    risk_nav["benchmark_nav"] = nav.set_index("date").benchmark_nav.loc[risk_nav.date].to_numpy()
    risk, risk_series, risk_dd = performance(risk_nav, risk_trades, fits)
    risk_dir = result / "ma20_cash"
    risk_dir.mkdir(exist_ok=True)
    risk_nav.to_csv(risk_dir / "nav.csv", index=False)
    risk_trades.to_csv(risk_dir / "trades.csv", index=False)
    risk_json = json.dumps(risk, indent=2)
    (risk_dir / "summary.json").write_text(risk_json + "\n", encoding="utf-8")
    print("MA20 cash filter", risk_json)
    fig, (ax, dd) = plt.subplots(2, 1, sharex=True, figsize=(10, 6),
                                 height_ratios=[2, 1], layout="constrained")
    for label, wealth, depth, color in [("Original", series, drawdown, "#697789"),
                                        ("MA20 cash filter", risk_series, risk_dd, "#186857")]:
        ax.plot(wealth, label=label, color=color, linewidth=1.3)
        dd.plot(100 * depth, color=color, linewidth=1.0)
    ax.set(title="Five-ETF rotation | Original vs. MA20 cash filter", ylabel="Net asset value")
    dd.set(ylabel="Drawdown (%)")
    ax.legend(frameon=False)
    for axis in (ax, dd):
        axis.grid(axis="y", alpha=0.2)
    fig.savefig(risk_dir / "comparison.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
