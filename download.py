"""Download unadjusted ETF daily bars and the exchange calendar with AKShare."""
import argparse
from pathlib import Path

import akshare as ak
import pandas as pd

ROOT = Path(__file__).resolve().parent
SYMBOLS = ("sh513100", "sh518880", "sh510300", "sh511010", "sz159915")


def main(end):
    target = ROOT / "data"
    target.mkdir(exist_ok=True)
    end = pd.Timestamp(end)
    calendar = pd.to_datetime(ak.calendar_trade_date_hist_sina()["trade_date"])
    if calendar.max() < end or not calendar.is_unique:
        raise ValueError("Sina calendar does not cover the requested cutoff")
    calendar = calendar[(calendar >= "2011-01-01") & (calendar <= end + pd.Timedelta(days=15))]
    frames = []
    for symbol in SYMBOLS:
        frame = ak.fund_etf_hist_em(symbol=symbol[2:], period="daily", start_date="20110101",
                                    end_date=end.strftime("%Y%m%d"), adjust="")
        frame = frame.rename(columns={"日期": "date", "开盘": "open", "最高": "high",
                                      "最低": "low", "收盘": "close", "成交量": "volume"})
        frame["date"] = pd.to_datetime(frame["date"])
        frame = frame.loc[frame.date <= end, ["date", "open", "high", "low", "close", "volume"]].copy()
        if frame.empty or frame.date.max() != calendar[calendar <= end].max():
            raise ValueError(f"Incomplete {symbol} through {end.date()}")
        frame["symbol"] = symbol
        frames.append(frame)
        print(symbol, frame.date.min().date(), frame.date.max().date(), len(frame), flush=True)
    pd.concat(frames).sort_values(["symbol", "date"]).to_csv(target / "bars.csv", index=False)
    calendar.sort_values().to_csv(target / "calendar.csv", header=["date"], index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--end", default="2026-11-27")
    main(parser.parse_args().end)


