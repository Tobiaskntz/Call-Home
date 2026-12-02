# Layer 1 — Person B: pricing tools and today's collar

Run (needs network; Yahoo is the only source):

```bash
python -m scripts.socle1_options            # TICKER = AAPL from config
# re-run on the same snapshot later:
python -m scripts.socle1_options --snapshot data/raw/options_chain_AAPL_YYYY-MM-DD.csv \
    --histories data/raw/histories_AAPL_YYYY-MM-DD.csv
python -m pytest tests/test_options.py
```

## Modules

| File | Content |
| --- | --- |
| `options/black_scholes.py` | BSM price with continuous dividend yield, greeks, implied vol (Brent) |
| `options/rates.py` | ^IRX discount yield → continuous rate; trailing dividend yield (no look-ahead) |
| `options/option_chain.py` | Chain download (~1, 3, 6, 12 months), cleaning, own IVs from mid, smile fit, skew scenarios, bid-ask spreads, strike steps |
| `options/vol_proxy.py` | Historical IV proxy = stock RV(63d) × VIX / S&P 500 RV(63d); fixed-premium variants |
| `options/collar.py` | Zero-cost call strike, rounding to listed strike, transaction costs, proportional close-out, market-quote collar, payoff |
| `options/assumptions.py` | B-side parameters (maturities, filters, skew multipliers, contract size, commission) |
| `scripts/socle1_options.py` | Full layer-1 pipeline: CSVs in `results/csv`, figures in `results/figures`, key numbers in `results/socle1_report_*.md` |

## Methodological choices

- **Implied vols** are recomputed from mid quotes with our own r and q; Yahoo's `impliedVolatility` is kept for reference only. Only out-of-the-money quotes are used (puts below the forward, calls above).
- **Smile**: per maturity, `sigma(k) = atm + b·k + c·k²` with `k = ln(K/F)`, fitted on 70–130 % moneyness, weighted by tightness of the quote.
- **Skew scenarios**: today's shape (b, c) is multiplied by 0.5 (faible), 1.0 (central, observed) and 1.5 (fort). The ATM level is left free so that layer 2 plugs in the historical proxy: `sigma_t(K) = proxy_t + b·k + c·k²`. The skew observed today is a scenario, never historical information.
- **Costs**: median relative spread `(ask − bid)/mid` by maturity and type on 75–125 % moneyness; a trade costs half the spread times the premium, plus an optional commission per contract.
- **Zero-cost collar**: put at `BASE_PUT_RATIO × S` rounded to the nearest listed put; call strike solved so that its premium finances the put; rounded to the nearest listed call strike; the premium residual (call − put) goes to the cash pocket. The market version buys the put at the ask and sells the call whose bid is closest to that ask.
- **Close-out**: when A sells shares, B closes `contracts × shares_sold / shares_before`, at mid ± half-spread. Fees are reported separately (`frais_options`).
- **Black-Scholes vs market**: errors in % of mid for four vol inputs (fitted smile, flat ATM, historical RV 63d, proxy), by maturity, type and moneyness bucket.
- **Data**: the script downloads its own history up to today (A's `data/download_data.py` stops at `DATA_END`), with the same Yahoo fields and units (split-adjusted `Close`, `Dividends`, ^IRX discount yield converted exactly as in `data/clean_data.py`).
- **Point in time**: the vol proxy uses closes up to t-1 by default (`lag=1`), like A's `adv_20` and `vol_daily_20`. Only today's comparison uses `lag=0`.
- **Limits**: European pricing of American options (binomial check in layer 3); a single ^IRX rate for all maturities; continuous dividend yield instead of discrete dividends; quotes and spot not perfectly synchronous outside market hours (run the script during US trading hours if possible).

## To validate with A at the end of layer 1

1. Skew multipliers (0.5 / 1 / 1.5) and use of the smile of the maturity closest to the monthly roll (≈ 30 days) in layer 2.
2. Cost convention: half-spread per trade + commission (0 by default).
3. Fractional contracts (theoretical cash settlement) vs whole contracts.
4. Cash ownership. Proposal consistent with A's ledger (`execution/reinvestment.py`): dividends stay with A (already in A's ledger); the option cash pocket (residual premiums, close-out cash, fees) and its interest at `risk_free_cc_prev` belong to B. A's ledger has no interest, so nothing is counted twice.
5. Vol input for layer 2: A uses 20-day vol on total returns for impact; B uses a 63-day proxy for pricing. Both are kept, each for its own use.
