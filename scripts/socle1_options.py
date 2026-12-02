"""Layer 1 (Person B): pricing tools applied to today's option chain.

Steps
-----
1. Download today's chain (~1, 3, 6, 12 months), stock history, ^VIX, ^GSPC, ^IRX.
2. Clean quotes, compute implied vols, fit the smile per maturity, define skew scenarios.
3. Measure bid-ask spreads (% of premium) and listed strike steps.
4. Build the historical implied-vol proxy and compare it with today's ATM vol.
5. Compare Black-Scholes premiums with market prices.
6. Price today's zero-cost collar (model and market quotes) and plot its payoff.

Usage
-----
    python -m scripts.socle1_options --ticker XXXX
    python -m scripts.socle1_options --ticker XXXX --snapshot data/raw/options_chain_XXXX_2026-11-30.csv

The raw chain is saved to data/raw so the analysis can be re-run on the same snapshot.
Outputs: results/csv/socle1_*_{ticker}_{asof}.csv and results/figures/socle1_*_{ticker}_{asof}.png
"""
from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from config import parameters as P
from options.black_scholes import bs_price
from options.collar import collar_payoff, market_collar, zero_cost_collar
from options.option_chain import (add_implied_vols, clean_chain, fetch_chain, fit_smiles,
                                  listed_strikes, otm_quotes, skew_scenarios, smile_vol,
                                  spread_stats, strike_steps)
from options.rates import irx_to_continuous, trailing_dividend_yield
from options.vol_proxy import compare_to_today, implied_vol_proxy, realized_vol

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
CSV_DIR = ROOT / "results" / "csv"
FIG_DIR = ROOT / "results" / "figures"
MONEYNESS_BUCKETS = [0.75, 0.85, 0.95, 1.05, 1.15, 1.25]


# --------------------------------------------------------------------------- data
def download_histories(ticker: str, end=None) -> dict:
    """Unadjusted stock Close + Dividends, and ^VIX, ^GSPC, ^IRX closes, up to today.

    Separate from data/download_data.py (Person A), which stops at DATA_END: today's
    chain needs today's spot, rate and VIX. Same Yahoo fields and units as A's files.
    """
    import yfinance as yf

    end = pd.Timestamp(end or date.today()) + pd.Timedelta(days=1)  # yfinance end is exclusive
    start = P.DATA_START
    hist = yf.Ticker(ticker).history(start=start, end=end, auto_adjust=False, actions=True)
    hist.index = hist.index.tz_localize(None).normalize()
    idx = yf.download([P.VIX_TICKER, P.MARKET_TICKER, P.RISK_FREE_TICKER], start=start, end=end,
                      auto_adjust=False, progress=False)["Close"]
    idx.index = pd.to_datetime(idx.index).tz_localize(None).normalize()
    return {
        "close": hist["Close"].rename("close"),
        "dividends": hist["Dividends"].rename("dividends"),
        "vix": idx[P.VIX_TICKER].dropna(),
        "market": idx[P.MARKET_TICKER].dropna(),
        "irx": idx[P.RISK_FREE_TICKER].dropna(),
    }


def save_histories(h: dict, path: Path) -> None:
    pd.concat(h, axis=1).to_csv(path, index_label="date")


def load_histories(path: Path) -> dict:
    df = pd.read_csv(path, index_col="date", parse_dates=True)
    out = {c: df[c].dropna() for c in ["close", "vix", "market", "irx"]}
    out["dividends"] = df["dividends"].fillna(0.0)
    return out


# --------------------------------------------------------------------------- analysis
def bs_vs_market(chain_iv: pd.DataFrame, fits: pd.DataFrame, r: float, q: float,
                 flat_vols: dict) -> pd.DataFrame:
    """Black-Scholes price errors (% of mid) by maturity, type and moneyness bucket."""
    df = chain_iv.merge(fits[["expiry", "atm", "b", "c"]], on="expiry", how="inner")
    df = df[(df["moneyness"] >= MONEYNESS_BUCKETS[0]) & (df["moneyness"] <= MONEYNESS_BUCKETS[-1])].copy()
    vol_inputs = {"smile": smile_vol(df["strike"], df["forward"], df["atm"], df["b"], df["c"]),
                  "flat_atm": df["atm"].to_numpy()}
    vol_inputs.update({name: np.full(len(df), v) for name, v in flat_vols.items()})
    for name, vol in vol_inputs.items():
        price = np.where(df["type"] == "call",
                         bs_price(df["spot"], df["strike"], df["T"], r, vol, q, "call"),
                         bs_price(df["spot"], df["strike"], df["T"], r, vol, q, "put"))
        df[f"bs_{name}"] = price
        df[f"err_{name}_pct"] = (price / df["mid"] - 1) * 100
    df["bucket"] = pd.cut(df["moneyness"], MONEYNESS_BUCKETS, include_lowest=True).astype(str)
    return df


def summarise_errors(detail: pd.DataFrame) -> pd.DataFrame:
    err_cols = [c for c in detail.columns if c.startswith("err_")]
    return (detail.groupby(["days", "type", "bucket"])[err_cols]
            .agg(["mean", lambda s: s.abs().mean()])
            .rename(columns={"<lambda_0>": "mean_abs"}, level=1)
            .round(2))


def todays_collars(chain_clean: pd.DataFrame, fits: pd.DataFrame, scen: pd.DataFrame,
                   spreads: pd.DataFrame, r: float, q: float, put_ratio: float) -> pd.DataFrame:
    rows = []
    for _, f in fits.iterrows():
        S = chain_clean["spot"].iloc[0]
        sp = spreads.set_index(["expiry", "type"])["median"]
        s_put = float(sp.get((f["expiry"], "put"), 0.0))
        s_call = float(sp.get((f["expiry"], "call"), 0.0))
        for _, s in scen[scen["expiry"] == f["expiry"]].iterrows():
            def vol_fn(k, s=s, F=f["forward"]):
                return smile_vol(k, F, s["atm"], s["b"], s["c"])
            quote = zero_cost_collar(
                S, f["T"], r, q, put_ratio, vol_fn, shares=100,  # one contract; per-share figures
                listed_puts=listed_strikes(chain_clean, f["expiry"], "put"),
                listed_calls=listed_strikes(chain_clean, f["expiry"], "call"),
                put_rel_spread=s_put, call_rel_spread=s_call)
            rows.append({"expiry": f["expiry"], "days": f["days"], "source": "model",
                         "scenario": s["scenario"], **quote.as_dict()})
        mkt = market_collar(chain_clean, f["expiry"], put_ratio)
        if mkt:
            rows.append({"source": "market", "scenario": "quotes", "T": f["T"], **mkt})
    return pd.DataFrame(rows)


def run_analysis(chain_raw: pd.DataFrame, hist: dict, ticker: str, asof: str,
                 put_ratio: float = P.BASE_PUT_RATIO, csv_dir: Path = CSV_DIR,
                 fig_dir: Path | None = FIG_DIR) -> dict:
    csv_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{ticker}_{asof}"
    asof_ts = pd.Timestamp(asof)

    r = float(irx_to_continuous(hist["irx"].loc[:asof_ts].iloc[-1]))
    q = trailing_dividend_yield(hist["dividends"], hist["close"], asof_ts)

    zero_bid = float((chain_raw["bid"] <= 0).mean())
    if zero_bid > 0.5:
        print(f"WARNING: {zero_bid:.0%} of quotes have no bid. The US market is probably closed; "
              "re-run between 15:30 and 22:00 (Paris time) for usable bid-ask quotes.")
    chain = clean_chain(chain_raw)
    chain_iv = add_implied_vols(chain, r, q)
    otm = otm_quotes(chain_iv)
    fits = fit_smiles(otm)
    if fits.empty:
        raise RuntimeError("Not enough clean quotes to fit any smile.")
    scen = skew_scenarios(fits, put_ratio)
    spreads = spread_stats(chain)
    steps = strike_steps(chain_raw)

    # lag=0: today's chain is compared with a proxy that uses today's close as well
    proxy = implied_vol_proxy(hist["close"].loc[:asof_ts], hist["vix"].loc[:asof_ts],
                              hist["market"].loc[:asof_ts], lag=0)
    atm_1m = float(fits.iloc[0]["atm"])
    proxy_cmp = compare_to_today(proxy, atm_1m)

    flat = {"hist_rv63": float(realized_vol(hist["close"].loc[:asof_ts]).iloc[-1]),
            "iv_proxy": proxy_cmp["iv_proxy_today"]}
    detail = bs_vs_market(otm, fits, r, q, flat)  # OTM only: ITM American options carry early-exercise value
    errors = summarise_errors(detail)
    collars = todays_collars(chain, fits, scen, spreads, r, q, put_ratio)

    summary = pd.Series({"ticker": ticker, "asof": asof, "spot": chain["spot"].iloc[0],
                         "r_cont": r, "q_cont": q, "put_ratio": put_ratio, **proxy_cmp,
                         "n_quotes_clean": len(chain), "n_quotes_raw": len(chain_raw)})

    outputs = {"smile_fits": fits, "skew_scenarios": scen, "spreads": spreads,
               "strike_steps": steps, "bs_vs_market": detail, "bs_errors": errors,
               "collars": collars, "vol_proxy": proxy}
    for name, df in outputs.items():
        df.to_csv(csv_dir / f"socle1_{name}_{tag}.csv", index=name in ("bs_errors", "vol_proxy"))
    summary.to_csv(csv_dir / f"socle1_summary_{tag}.csv", header=["value"])
    outputs["summary"] = summary

    write_report(outputs, csv_dir.parent / f"socle1_report_{tag}.md")

    if fig_dir is not None:
        make_figures(otm, fits, detail, collars, proxy, atm_1m, put_ratio, fig_dir, tag)
    return outputs


def _md(df: pd.DataFrame) -> str:
    """Plain markdown table (no tabulate dependency)."""
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(f"{v:.4g}" if isinstance(v, float) else str(v) for v in row) + " |")
    return "\n".join(lines)


def write_report(out: dict, path: Path) -> None:
    """Key layer-1 numbers for the end-of-layer synthesis with Person A."""
    s = out["summary"]
    fits = out["smile_fits"].assign(atm_pct=lambda d: d["atm"] * 100)[
        ["days", "atm_pct", "skew_90_110_pts", "rmse_vol_pts", "n_quotes"]]
    spreads = out["spreads"].pivot_table(index="days", columns="type", values="median").mul(100).round(1)
    spreads.columns = [f"spread_median_{c}_pct" for c in spreads.columns]
    steps = out["strike_steps"][["days", "step", "step_pct_spot"]]
    col = out["collars"]
    model = col[(col["source"] == "model")][["days", "scenario", "put_strike", "call_strike", "cap_pct",
                                              "net_premium", "cost_per_share"]].copy()
    model["cap_pct"] *= 100
    market = col[col["source"] == "market"][["days", "put_strike", "put_ask", "call_strike", "call_bid",
                                              "cap_pct", "net_premium"]].copy()
    market["cap_pct"] *= 100
    err = out["bs_vs_market"].groupby("days")[[c for c in out["bs_vs_market"].columns
                                                if c.startswith("err_")]].apply(lambda d: d.abs().median())
    text = f"""# Layer 1 — options ({s['ticker']}, {s['asof']})

Spot {s['spot']:.2f} USD · r = {s['r_cont']:.2%} (^IRX, continuous) · q = {s['q_cont']:.2%} · put at {s['put_ratio']:.0%}

## Smile of the day
{_md(fits)}

## Bid-ask spreads (median, % of mid) and strike steps
{_md(spreads.reset_index())}

{_md(steps)}

## Historical implied-vol proxy vs today
- 1-month ATM vol (market): {s['atm_iv_market']:.1%}
- Proxy today: {s['iv_proxy_today']:.1%} (error {s['proxy_error_pts']:+.1f} vol pts); 63-day realised vol: {s['stock_rv_today']:.1%}
- Market ATM vol / realised vol: {s['market_iv_over_rv']:.2f}; share of past proxy values below today's market vol: {s['proxy_percentile_of_market_iv']:.0%}

## Black-Scholes vs market (median absolute error, % of mid, OTM quotes)
{_md(err.round(1).reset_index())}

## Zero-cost collar of the day (per share; cap in % above spot)
Model (fitted smile, listed strikes, residual premium to cash):
{_md(model)}

Market quotes (put bought at ask, call sold at bid):
{_md(market)}
"""
    path.write_text(text, encoding="utf-8")


# --------------------------------------------------------------------------- figures
def make_figures(otm, fits, detail, collars, proxy, atm_1m, put_ratio, fig_dir: Path, tag: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir.mkdir(parents=True, exist_ok=True)

    # 1. Smile per maturity
    fig, ax = plt.subplots(figsize=(8, 5))
    for _, f in fits.iterrows():
        g = otm[otm["expiry"] == f["expiry"]]
        g = g[(g["moneyness"] > 0.65) & (g["moneyness"] < 1.35)]
        line, = ax.plot(np.exp(g["log_moneyness"]), g["iv"] * 100, "o", ms=3, alpha=0.6)
        m = np.linspace(0.7, 1.3, 100)
        ax.plot(m, smile_vol(m, 1.0, f["atm"], f["b"], f["c"]) * 100, color=line.get_color(),
                label=f"{f['days']} j (skew 90-110 : {f['skew_90_110_pts']:.1f} pts)")
    ax.axvline(put_ratio, ls=":", c="grey")
    ax.set(xlabel="K / F", ylabel="Volatilité implicite (%)", title="Smile du jour (OTM, ajustement quadratique)")
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(fig_dir / f"socle1_smile_{tag}.png", dpi=150); plt.close(fig)

    # 2. BS vs market
    fig, ax = plt.subplots(figsize=(8, 5))
    for col, lab in (("err_flat_atm_pct", "Vol ATM plate"), ("err_smile_pct", "Smile ajusté"),
                     ("err_iv_proxy_pct", "Proxy de vol historique")):
        ax.scatter(detail["moneyness"], detail[col], s=6, alpha=0.5, label=lab)
    ax.axhline(0, c="k", lw=0.8)
    ax.set(xlabel="K / S", ylabel="Erreur BS / mid (%)", title="Primes Black-Scholes face au marché",
           ylim=(-100, 100))
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(fig_dir / f"socle1_bs_vs_market_{tag}.png", dpi=150); plt.close(fig)

    # 3. Collar payoff (maturity closest to 3 months, central scenario)
    model = collars[(collars["source"] == "model") & (collars["scenario"] == "central")]
    if not model.empty:
        c = model.iloc[int(np.argmin(np.abs(model["days"].to_numpy() - 91)))]
        S = c["spot"]
        ST = np.linspace(0.5 * S, 1.5 * S, 300)
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(ST / S * 100, ST / S * 100, label="Bloc non couvert")
        ax.plot(ST / S * 100, collar_payoff(ST, c["put_strike"], c["call_strike"], c["net_premium"]) / S * 100,
                label=f"Collar {int(c['days'])} j : put {c['put_strike']:g} / call {c['call_strike']:g}")
        ax.set(xlabel="Prix à l'échéance (% du spot)", ylabel="Valeur par action (% du spot)",
               title="Payoff du collar zero-cost à l'échéance")
        ax.legend(fontsize=8); ax.grid(alpha=0.3)
        fig.tight_layout(); fig.savefig(fig_dir / f"socle1_collar_payoff_{tag}.png", dpi=150); plt.close(fig)

    # 4. Historical proxy vs today's ATM vol
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(proxy.index, proxy["iv_proxy"] * 100, lw=0.8, label="Proxy de vol implicite")
    ax.plot(proxy.index, proxy["stock_rv"] * 100, lw=0.8, alpha=0.7, label="Vol réalisée 63 j")
    ax.axhline(atm_1m * 100, c="r", ls="--", label=f"Vol ATM 1 mois du jour ({atm_1m * 100:.1f} %)")
    ax.set(ylabel="%", title="Proxy de volatilité implicite historique")
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(fig_dir / f"socle1_vol_proxy_{tag}.png", dpi=150); plt.close(fig)


# --------------------------------------------------------------------------- CLI
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ticker", default=P.TICKER)
    ap.add_argument("--put-ratio", type=float, default=P.BASE_PUT_RATIO)
    ap.add_argument("--snapshot", type=Path, help="Re-use a saved raw chain instead of downloading")
    ap.add_argument("--histories", type=Path, help="Re-use saved histories instead of downloading")
    args = ap.parse_args()
    if not args.ticker:
        raise SystemExit("Set TICKER in config/parameters.py or pass --ticker.")
    ticker = args.ticker.upper()
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    if args.snapshot:
        chain_raw = pd.read_csv(args.snapshot)
        asof = chain_raw["asof"].iloc[0]
    else:
        asof = date.today().isoformat()
    if args.histories:
        hist = load_histories(args.histories)
    else:
        hist = download_histories(ticker, end=asof)
        save_histories(hist, RAW_DIR / f"histories_{ticker}_{asof}.csv")
    if not args.snapshot:
        spot = float(hist["close"].iloc[-1])
        chain_raw = fetch_chain(ticker, spot, asof)
        chain_raw.to_csv(RAW_DIR / f"options_chain_{ticker}_{asof}.csv", index=False)

    out = run_analysis(chain_raw, hist, ticker, asof, args.put_ratio)
    pd.set_option("display.width", 160)
    print(out["summary"].to_string())
    print("\nSmiles:\n", out["smile_fits"].round(4).to_string(index=False))
    print(f"\nReport: {CSV_DIR.parent / f'socle1_report_{ticker}_{asof}.md'}")
    print("\nCollars:\n", out["collars"][["days", "source", "scenario", "put_strike", "call_strike",
                                           "floor_pct", "cap_pct", "net_premium"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
