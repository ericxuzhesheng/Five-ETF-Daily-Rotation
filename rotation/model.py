"""Walk-forward monthly Ridge fits and daily scores."""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from .settings import FEATURES, PRICE_FEATURES, LISTED, START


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
