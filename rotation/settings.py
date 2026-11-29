from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
LISTED = {"sh513100": "2013-05-15", "sh518880": "2013-07-29", "sh510300": "2012-05-28",
          "sh511010": "2013-03-25", "sz159915": "2011-12-09"}
HALTS = {"sh513100": ["2022-01-13"], "sz159915": ["2021-02-08"]}
PRICE_FEATURES = ["momentum", "reversal", "trend", "rsi", "bias"]
FEATURES = PRICE_FEATURES + ["month_start"]
FEE = 0.0001
HURDLE = 0.0002
START = pd.Timestamp("2014-01-01")
