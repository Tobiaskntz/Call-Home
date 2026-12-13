"""Layer 2 (Person B): backtest M4 and M5 on A's schedules, all horizons and skew scenarios.

Prerequisites (run once, from the repository root):
    python -m data.download_data          # A: raw Yahoo CSVs
    python -m data.clean_data             # A: data/processed/{TICKER}_clean.csv
    python -m scripts.socle1_options      # B layer 1: smile, spreads, strike step (optional,
                                          #   placeholders in options/assumptions.py otherwise)
    python -m backtesting.historical_execution   # A: unhedged IS per window (optional, for the
                                                 #   hedged-vs-unhedged frontier)
Then:
    python -m scripts.couche2_hedging [--no-daily] [--all-daily] [--quick]

Outputs (results/csv, results/figures):
    couche2_hedge_windows_{TICKER}.csv     one row per window x horizon x schedule x model x scenario
    couche2_hedge_summary_{TICKER}.csv     aggregates per split, schedule, horizon, model, scenario
    couche2_is_frontier_{TICKER}.csv       hedged vs unhedged IS (needs A's backtest file)
    hedge_daily/*.csv                      B exchange files (central scenario by default)
    couche2_*.png                          figures
"""
from __future__ import annotations

import argparse
import glob
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from backtesting.hedge_backtest import (aggregate_hedges, combine_with_execution, is_frontier,
                                        load_layer1, run)
from config.parameters import TICKER

ROOT = Path(__file__).resolve().parents[1]
CSV_DIR = ROOT / "results" / "csv"
FIG_DIR = ROOT / "results" / "figures"


def latest_execution_file(csv_dir: Path, ticker: str) -> Path | None:
    files = sorted(glob.glob(str(csv_dir / f"{ticker}_backtest_windows_*.csv")))
    files = [f for f in files if "extended" not in f]
    return Path(files[0]) if files else None


def make_figures(summary: pd.DataFrame, frontier: pd.DataFrame | None, fig_dir: Path, ticker: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir.mkdir(parents=True, exist_ok=True)
    s = summary[(summary["split"] == "calibration") & (summary["scenario"] == "central")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    for ax, hedge in zip(axes, ("M4", "M5")):
        for (model, k), g in s[s["hedge"] == hedge].groupby(["model", "parameter"]):
            lab = "TWAP (M2)" if model == "M2" else f"AC (M3, κT={k:g})"
            ax.errorbar(g["days"], g["gain_mean_bps"], yerr=g["gain_std_bps"], marker="o", capsize=3, label=lab)
        ax.axhline(0, c="k", lw=0.8)
        ax.set(title=f"{hedge} — gain de couverture (calibration, skew central)",
               xlabel="Horizon d'exécution (séances)", xscale="log", xticks=[21, 63, 126, 252])
        ax.set_xticklabels(["21", "63", "126", "252"])
    axes[0].set_ylabel("Gain moyen ± écart-type (pb du bloc)")
    axes[0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(fig_dir / f"couche2_hedge_gain_{ticker}.png", dpi=150); plt.close(fig)

    if frontier is not None and not frontier.empty:
        f = frontier[(frontier["split"] == "calibration") & (frontier["scenario"] == "central")]
        fig, ax = plt.subplots(figsize=(8, 6))
        markers = {"none": "o", "M4": "s", "M5": "^"}
        for (hedge, model, k), g in f.groupby(["hedge", "model", "parameter"]):
            g = g.sort_values("days")
            lab = f"{'TWAP' if model == 'M2' else f'AC κT={k:g}'} — {'sans couverture' if hedge == 'none' else hedge}"
            ax.plot(g["is_es95_bps"], g["is_mean_bps"], marker=markers[hedge], label=lab, alpha=0.85)
            for _, r in g.iterrows():
                ax.annotate(str(int(r["days"])), (r["is_es95_bps"], r["is_mean_bps"]), fontsize=6,
                            xytext=(3, 3), textcoords="offset points")
        ax.set(xlabel="ES 95 % de l'IS (pb, queue des coûts)", ylabel="IS moyen (pb)",
               title="Frontière coût / risque : avec et sans couverture (calibration, skew central)")
        ax.legend(fontsize=7)
        fig.tight_layout(); fig.savefig(fig_dir / f"couche2_frontier_{ticker}.png", dpi=150); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-daily", action="store_true", help="skip daily exchange files")
    ap.add_argument("--all-daily", action="store_true", help="daily files for all skew scenarios")
    ap.add_argument("--quick", action="store_true", help="first 6 windows only (smoke test)")
    args = ap.parse_args()

    data_path = ROOT / "data" / "processed" / f"{TICKER}_clean.csv"
    if not data_path.exists():
        raise SystemExit(f"{data_path} missing: run python -m data.download_data then python -m data.clean_data")
    data = pd.read_csv(data_path, parse_dates=["Date"]).set_index("Date").sort_index()

    layer1 = load_layer1(CSV_DIR, TICKER)
    if layer1["source"] == "fallback":
        print("WARNING: no layer-1 results found; using placeholder smile/spreads/step "
              "(options/assumptions.py). Run python -m scripts.socle1_options first for final numbers.")
    print("Layer-1 inputs:", json.dumps(layer1, indent=1))

    from backtesting.historical_execution import windows
    origins = windows(data, evaluation_days=252)
    if args.quick:
        origins = origins[:6]
    daily_dir = None if args.no_daily else CSV_DIR / "hedge_daily"
    t0 = time.time()
    results = run(data, layer1, origins, daily_dir=daily_dir,
                  daily_scenarios=tuple(layer1["smiles"]) if args.all_daily else ("central",))
    print(f"{len(results)} simulations in {time.time() - t0:.0f} s "
          f"({results['status'].value_counts().to_dict()})")

    CSV_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(CSV_DIR / f"couche2_hedge_windows_{TICKER}.csv", index=False)
    summary = aggregate_hedges(results)
    summary.to_csv(CSV_DIR / f"couche2_hedge_summary_{TICKER}.csv", index=False)
    (CSV_DIR / f"couche2_inputs_{TICKER}.json").write_text(json.dumps(layer1, indent=1))

    frontier = None
    exe = latest_execution_file(CSV_DIR, TICKER)
    if exe is None:
        print("A's backtest file not found (results/csv/*_backtest_windows_*.csv): "
              "run python -m backtesting.historical_execution for the hedged-vs-unhedged frontier.")
    else:
        combined = combine_with_execution(results, pd.read_csv(exe))
        frontier = is_frontier(combined)
        combined.to_csv(CSV_DIR / f"couche2_is_windows_{TICKER}.csv", index=False)
        frontier.to_csv(CSV_DIR / f"couche2_is_frontier_{TICKER}.csv", index=False)
        print(f"Combined with {exe.name}")

    make_figures(summary, frontier, FIG_DIR, TICKER)
    pd.set_option("display.width", 200)
    cols = ["split", "model", "parameter", "days", "hedge", "gain_mean_bps", "gain_std_bps",
            "put_bought_bps", "fees_bps"]
    print(summary[summary["scenario"] == "central"][cols].round(1).to_string(index=False))


if __name__ == "__main__":
    main()
