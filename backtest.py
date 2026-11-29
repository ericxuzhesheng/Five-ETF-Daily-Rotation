"""Run either experiment or reproduce the side-by-side comparison."""
import argparse
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from rotation.features import prepare
from rotation.model import scores
from rotation.portfolio import performance, simulate
from rotation.settings import FEE, LISTED, ROOT


def buy_and_hold(panel, dates):
    # Buy the five ETFs in equal amounts at the first executable open and hold.
    first = panel[panel.date == dates.iloc[0]].set_index("symbol")
    allocation = 1 / (len(LISTED) * (1 + FEE) * first.open * first.units)
    closes = panel.pivot(index="date", columns="symbol", values="marked_close").loc[dates]
    if allocation.isna().any() or closes.isna().any().any():
        raise ValueError("Benchmark requires executable first opens and complete valuations")
    return (closes @ allocation).to_numpy()


def plot_baseline(result, series, drawdown, nav):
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


def plot_comparison(result, series, drawdown, risk_series, risk_dd):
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
    fig.savefig(result / "comparison.png", dpi=160)
    plt.close(fig)


def main(variant="both"):
    panel = prepare()
    predictions, fits = scores(panel)
    result = ROOT / "results"
    shared = result / "shared"
    shared.mkdir(exist_ok=True, parents=True)
    predictions.to_csv(shared / "scores.csv", index=False)
    fits.to_csv(shared / "fits.csv", index=False)

    variants = ("baseline", "ma20_cash") if variant == "both" else (variant,)
    curves = {}
    for name in variants:
        nav, trades = simulate(panel, predictions, ma20_cash=name == "ma20_cash")
        nav["benchmark_nav"] = buy_and_hold(panel, nav.date)
        summary, series, drawdown = performance(nav, trades, fits)
        folder = result / name
        folder.mkdir(exist_ok=True)
        nav.to_csv(folder / "nav.csv", index=False)
        trades.to_csv(folder / "trades.csv", index=False)
        output = json.dumps(summary, indent=2)
        (folder / "summary.json").write_text(output + "\n", encoding="utf-8")
        print(name, output)
        curves[name] = (series, drawdown)
        if name == "baseline":
            plot_baseline(folder, series, drawdown, nav)
    if variant == "both":
        plot_comparison(result, *curves["baseline"], *curves["ma20_cash"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=["baseline", "ma20_cash", "both"], default="both")
    main(parser.parse_args().variant)
