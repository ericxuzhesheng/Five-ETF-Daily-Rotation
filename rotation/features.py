"""Build the daily feature panel and forward return labels."""
import numpy as np
import pandas as pd
import talib

from .settings import ROOT, LISTED, HALTS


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
