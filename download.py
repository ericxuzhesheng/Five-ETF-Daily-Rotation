"""Download unadjusted ETF daily bars and the exchange calendar with AKShare."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import akshare as ak
import pandas as pd

from rotation.features import build_panel
from rotation.settings import ROOT, LISTED


def main(end):
    target = ROOT / "data"
    target.mkdir(exist_ok=True)
    end = pd.Timestamp(end)
    calendar = pd.to_datetime(ak.calendar_trade_date_hist_sina()["trade_date"])
    if calendar.max() <= end or not calendar.is_unique:
        raise ValueError("Sina calendar does not cover the requested cutoff")
    calendar = calendar[(calendar >= "2011-01-01") & (calendar <= end + pd.Timedelta(days=15))]
    frames = []
    for symbol in LISTED:
        frame = ak.fund_etf_hist_em(symbol=symbol[2:], period="daily", start_date="20110101",
                                    end_date=end.strftime("%Y%m%d"), adjust="")
        frame = frame.rename(columns={"日期": "date", "开盘": "open", "最高": "high",
                                      "最低": "low", "收盘": "close", "成交量": "volume"})
        frame["date"] = pd.to_datetime(frame["date"])
        frame = frame.loc[frame.date <= end, ["date", "open", "high", "low", "close", "volume"]].copy()
        if frame.empty:
            raise ValueError(f"Incomplete {symbol} through {end.date()}")
        frame["symbol"] = symbol
        frames.append(frame)
        print(symbol, frame.date.min().date(), frame.date.max().date(), len(frame), flush=True)
    bars = pd.concat(frames).sort_values(["symbol", "date"])
    calendar = calendar.sort_values()
    if bars.date.max() != calendar[calendar <= end].max():
        raise ValueError("Latest session missing for the entire universe")
    build_panel(bars, pd.DatetimeIndex(calendar, name="date"))
    with TemporaryDirectory(dir=target) as staging:
        stage = Path(staging)
        bars.to_csv(stage / "bars.csv", index=False)
        calendar.to_csv(stage / "calendar.csv", header=["date"], index=False)
        for name in ("calendar.csv", "bars.csv"):
            (stage / name).replace(target / name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--end", default="2026-11-27")
    main(parser.parse_args().end)
