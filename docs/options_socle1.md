# Layer 1 — Person B: pricing tools and today's collar

Run (needs network; Yahoo is the only source):

```bash
python -m scripts.socle1_options --ticker XXXX
# re-run on the same snapshot later:
python -m scripts.socle1_options --ticker XXXX \
    --snapshot data/raw/options_chain_XXXX_YYYY-MM-DD.csv \
    --histories data/raw/histories_XXXX_YYYY-MM-DD.csv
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
| `scripts/socle1_options.py` | Full layer-1 pipeline: CSVs in `results/csv`, figures in `results/figures` |

## Methodological choices

- **Implied vols** are recomputed from mid quotes with our own r and q; Yahoo's `impliedVolatility` is kept for reference only. Only out-of-the-money quotes are used (puts below the forward, calls above).
- **Smile**: per maturity, `sigma(k) = atm + b·k + c·k²` with `k = ln(K/F)`, fitted on 70–130 % moneyness, weighted by tightness of the quote.
- **Skew scenarios**: today's shape (b, c) is multiplied by 0.5 (faible), 1.0 (central, observed) and 1.5 (fort). The ATM level is left free so that layer 2 plugs in the historical proxy: `sigma_t(K) = proxy_t + b·k + c·k²`. The skew observed today is a scenario, never historical information.
- **Costs**: median relative spread `(ask − bid)/mid` by maturity and type on 75–125 % moneyness; a trade costs half the spread times the premium, plus an optional commission per contract.
- **Zero-cost collar**: put at `BASE_PUT_RATIO × S` rounded to the nearest listed put; call strike solved so that its premium finances the put; rounded to the nearest listed call strike; the premium residual (call − put) goes to the cash pocket. The market version buys the put at the ask and sells the call whose bid is closest to that ask.
- **Close-out**: when A sells shares, B closes `contracts × shares_sold / shares_before`, at mid ± half-spread. Fees are reported separately (`frais_options`).
- **Black-Scholes vs market**: errors in % of mid for four vol inputs (fitted smile, flat ATM, historical RV 63d, proxy), by maturity, type and moneyness bucket.
- **Limits**: European pricing of American options (binomial check in layer 3); a single ^IRX rate for all maturities; continuous dividend yield instead of discrete dividends; quotes and spot not perfectly synchronous outside market hours (run the script during US trading hours if possible).

## To validate with A at the end of layer 1

1. Skew multipliers (0.5 / 1 / 1.5) and use of the smile of the maturity closest to the monthly roll (≈ 30 days) in layer 2.
2. Cost convention: half-spread per trade + commission (0 by default).
3. Fractional contracts (theoretical cash settlement) vs whole contracts.
4. Owner of the cash pocket interest (convention file: "agree a single owner").
