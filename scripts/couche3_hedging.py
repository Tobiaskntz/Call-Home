"""Layer 3 (Person B): M5*, M6, ratchet variant and binomial check.

Prerequisites: A's clean data and A's backtest file (see docs/options_socle3.md);
B's layer-1 results are used if present (placeholders otherwise).

    python -m scripts.couche3_hedging [--quick]

Outputs in results/csv (couche3_*_AAPL.csv) and results/figures (couche3_*_AAPL.png).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from backtesting.hedge_backtest import load_layer1, prepare_market
from backtesting.hedge_layer3 import (LAMBDAS, binomial_check, calibration_vol_threshold, frontier_for,
                                      illustrative_variants, m5_variant, m6_variant, out_of_sample,
                                      rule_from_label, run_variants, select_m5star, select_m6,
                                      variants_m5star, variants_m6)
from config.parameters import TICKER
from scripts.couche2_hedging import latest_execution_file

ROOT = Path(__file__).resolve().parents[1]
CSV_DIR = ROOT / "results" / "csv"
FIG_DIR = ROOT / "results" / "figures"
LAM_FIG = 1e-4


def log(msg, t0):
    print(f"[{time.time() - t0:6.0f} s] {msg}", flush=True)


def figures(front: pd.DataFrame, oos: pd.DataFrame, ratchet: pd.DataFrame):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    col = f"ac_lambda_{LAM_FIG:g}"
    cal = front[(front["split"] == "calibration") & front["hedge"].str.startswith("M5*")
                & (front["model"] == "M3") & (front["parameter"] == 1.0)].copy()
    cal["ratio"] = cal["hedge"].str.split("_").str[1].astype(float)
    fig, ax = plt.subplots(figsize=(8, 5))
    for days, g in cal.groupby("days"):
        g = g.sort_values("ratio")
        ax.plot(g["ratio"] * 100, g[col], marker="o", label=f"{days} séances")
    ax.set(xlabel="Strike du put (% du spot)", ylabel=f"E[IS] + λ Var[IS], λ = {LAM_FIG:g} (pb)",
           title="M5* : critère d'Almgren-Chriss selon le strike (calibration, AC κT = 1)")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(FIG_DIR / f"couche3_m5star_criterion_{TICKER}.png", dpi=150); plt.close(fig)

    o = oos[(oos["lam"] == LAM_FIG) & (oos["model"] == "M3") & (oos["parameter"] == 1.0)]
    fig, ax = plt.subplots(figsize=(8, 6))
    for variant, g in o.groupby("variant"):
        g = g.sort_values("days")
        ax.plot(g["is_es95_bps"], g["is_mean_bps"], marker="o", label=variant)
        for _, r in g.iterrows():
            ax.annotate(str(int(r["days"])), (r["is_es95_bps"], r["is_mean_bps"]), fontsize=7,
                        xytext=(3, 3), textcoords="offset points")
    ax.set(xlabel="ES 95 % de l'IS (pb)", ylabel="IS moyen (pb)",
           title=f"Validation 2019–2024 (hors échantillon), AC κT = 1, λ = {LAM_FIG:g}")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(FIG_DIR / f"couche3_validation_frontier_{TICKER}.png", dpi=150); plt.close(fig)

    if not ratchet.empty:
        r = ratchet.groupby(["hedge", "days"])["unfinanced_rolls"].mean().unstack(0)
        if r.empty:
            return
        ax = r.plot(kind="bar", figsize=(8, 4.5))
        ax.set(xlabel="Horizon (séances)", ylabel="Renouvellements non finançables par fenêtre",
               title="Cliquet : renouvellements où le coût nul est impossible")
        plt.tight_layout(); plt.savefig(FIG_DIR / f"couche3_ratchet_{TICKER}.png", dpi=150); plt.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="4 windows per split, 2 horizons (smoke test)")
    args = ap.parse_args()
    t0 = time.time()

    data_path = ROOT / "data" / "processed" / f"{TICKER}_clean.csv"
    exe = latest_execution_file(CSV_DIR, TICKER)
    if not data_path.exists() or exe is None:
        raise SystemExit("Missing A's clean data or backtest file: run python -m data.download_data, "
                         "python -m data.clean_data and python -m backtesting.historical_execution first.")
    data = pd.read_csv(data_path, parse_dates=["Date"]).set_index("Date").sort_index()
    execution = pd.read_csv(exe)
    layer1 = load_layer1(CSV_DIR, TICKER)
    if layer1["source"] == "fallback":
        print("WARNING: no layer-1 results found; placeholder smile/spreads/step are used.")

    from backtesting.historical_execution import windows
    origins = windows(data, evaluation_days=252)
    horizons = (21, 63, 126, 252)
    if args.quick:
        origins = [o for o in origins if o[1] == "calibration"][:4] + [o for o in origins if o[1] == "validation"][:4]
        horizons = (21, 126)
    cal = [o for o in origins if o[1] == "calibration"]
    val = [o for o in origins if o[1] == "validation"]
    market = prepare_market(data)
    threshold = calibration_vol_threshold(data)
    log(f"{len(cal)} calibration and {len(val)} validation windows; vol threshold (median 2012-2017 proxy) = {threshold:.3f}", t0)

    # 1. M5*: constant put ratio grid, all windows
    m5s = run_variants(data, layer1, origins, variants_m5star(), horizons=horizons, market=market)
    log(f"M5* grid: {len(m5s)} simulations", t0)
    # 2. M6: rule grid on calibration only, illustrative rule everywhere
    m6g = run_variants(data, layer1, cal, variants_m6(threshold), horizons=horizons, market=market)
    m6i = run_variants(data, layer1, origins, illustrative_variants(threshold), horizons=horizons, market=market)
    log(f"M6 grid (calibration): {len(m6g)} simulations", t0)

    hedges = pd.concat([m5s, m6g, m6i], ignore_index=True)
    front = frontier_for(hedges, execution)
    chosen5 = select_m5star(front)
    chosen6 = select_m6(front)

    # 3. chosen M6 rules out of sample
    rules = {h: m6_variant(rule_from_label(h, threshold)) for h in chosen6["hedge"].unique()}
    m6v = run_variants(data, layer1, val, rules, horizons=horizons, market=market)
    hedges = pd.concat([hedges, m6v], ignore_index=True)
    front = frontier_for(hedges, execution)
    oos = out_of_sample(front, chosen5, chosen6)
    log("selection and validation done", t0)

    # 4. ratchet variant: M5 85 % and the chosen M6 rule (lambda = 1e-4), all windows
    m6_best = chosen6.loc[chosen6["lam"] == LAM_FIG, "hedge"].iloc[0]
    ratchet_variants = {"M5 85% cliquet": m5_variant(0.85, ratchet=True),
                        "M6 cliquet": m6_variant(rule_from_label(m6_best, threshold), ratchet=True)}
    rat = run_variants(data, layer1, origins, ratchet_variants, horizons=horizons, market=market)
    rat_front = frontier_for(pd.concat([rat, m5s[m5s["hedge"] == "M5*_0.85"]]), execution)
    rat_summary = rat.groupby(["split", "hedge", "days"]).agg(
        windows=("hedge_gain_bps", "size"), unfinanced_rolls=("unfinanced_rolls", "mean"),
        share_windows_unfinanced=("unfinanced_rolls", lambda s: (s > 0).mean()),
        unfinanced_cost_bps=("unfinanced_cost_bps", "mean"), ratchet_binding=("ratchet_binding", "mean"),
        rolls=("rolls", "mean"), gain_mean_bps=("hedge_gain_bps", "mean")).reset_index()
    log("ratchet done", t0)

    # 5. skew robustness of the chosen variants (validation)
    robust = []
    for scen in [s for s in layer1["smiles"] if s != "central"]:
        r = run_variants(data, layer1, val, {"M5*_0.85": m5_variant(0.85), m6_best: rules[m6_best]},
                         scenario=scen, horizons=horizons, market=market)
        robust.append(frontier_for(r, execution))
    robust = pd.concat(robust, ignore_index=True) if robust else pd.DataFrame()
    log("skew robustness done", t0)

    # 6. binomial check
    binom = binomial_check(data, layer1, n=60 if args.quick else 300)
    log("binomial check done", t0)

    CSV_DIR.mkdir(parents=True, exist_ok=True)
    out = {"windows": hedges, "frontier": front, "m5star_choice": chosen5, "m6_choice": chosen6,
           "out_of_sample": oos, "ratchet_windows": rat, "ratchet_summary": rat_summary,
           "ratchet_frontier": rat_front, "skew_robustness": robust, "binomial": binom}
    for name, df in out.items():
        df.to_csv(CSV_DIR / f"couche3_{name}_{TICKER}.csv", index=False)
    meta = dict(layer1_source=layer1["source"], vol_threshold=threshold, lambdas=LAMBDAS,
                m6_rules={r["hedge"]: rule_from_label(r["hedge"], threshold).as_dict()
                          for _, r in chosen6.iterrows()})
    (CSV_DIR / f"couche3_inputs_{TICKER}.json").write_text(json.dumps(meta, indent=1, default=float))
    figures(front, oos, rat)

    pd.set_option("display.width", 200)
    print("\nM6 rule chosen per lambda:\n", chosen6.to_string(index=False))
    print("\nM5* put ratio chosen (lambda = 1e-4):\n",
          chosen5[chosen5["lam"] == LAM_FIG].pivot_table(index=["model", "parameter"], columns="days",
                                                         values="put_ratio").to_string())
    print("\nValidation, lambda = 1e-4 (bps):\n",
          oos[oos["lam"] == LAM_FIG].pivot_table(index=["model", "parameter", "days"], columns="variant",
                                                 values="criterion_val").round(0).to_string())
    print("\nRatchet:\n", rat_summary.round(2).to_string(index=False))
    print("\nBinomial: early-exercise premium put {:.3f} % (max {:.3f}), call {:.3f} % (max {:.3f}), "
          "net collar {:.3f} bps of spot; tree vs BS error {:.3f} %".format(
              binom["put_early_ex_pct"].mean(), binom["put_early_ex_pct"].max(),
              binom["call_early_ex_pct"].mean(), binom["call_early_ex_pct"].max(),
              binom["net_early_ex_bps_spot"].mean(), binom["put_tree_error_pct"].abs().mean()))
    log("done", t0)


if __name__ == "__main__":
    main()
