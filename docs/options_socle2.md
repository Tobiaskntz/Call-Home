# Layer 2 — Person B: backtest of M4 and M5

```bash
python -m data.download_data                 # A: raw data (once)
python -m data.clean_data                    # A: data/processed/AAPL_clean.csv
python -m scripts.socle1_options             # B layer 1 (weekday, US market hours)
python -m backtesting.historical_execution   # A: unhedged IS per window
python -m scripts.couche2_hedging            # B layer 2 (~1-2 min)
python -m pytest tests/test_hedging.py
```

## What is simulated

For every A window (calibration 2012–2017, validation 2019–2024), horizon (21, 63, 126, 252 sessions), schedule (M2 TWAP, M3 Almgren–Chriss κT = 1 and 3), skew scenario (faible, central, fort) and hedge model:

- **M4 protective put**: 1-month put at 85 % of spot on the shares still held, bought from B's cash pocket.
- **M5 rolling zero-cost collar**: same put, plus a short call whose strike is solved so that its premium finances the put.

Block = 10 × adv_20 (A's rule). M1 is not hedged (sold on day 1).

## Timing and accounting

- Path index 0 = arrival close (session j−1), where the first options are opened on the full block. Sessions 1…252 = A's evaluation window.
- At each close: (1) interest on the pocket at `risk_free_cc_prev`; (2) expiry settlement in cash if the option reaches its expiry session (21 sessions after the roll); (3) A's sale of the day and pro-rata close-out of the options at model mid minus half-spread; (4) renewal on the remaining shares if the options expired.
- Pricing at the close of t uses closes up to t: ATM vol = historical proxy (stock RV 63 d × VIX / S&P 500 RV 63 d), smile shape (b, c) of the chosen skew scenario, r = `risk_free_cc`, q = trailing dividend yield. The maturity priced is the real calendar time to the settlement session.
- Strikes rounded to a listed grid (increment 1 / 2.5 / 5 × 10ⁿ closest to the layer-1 step in % of spot); the call is never below spot; the residual premium goes to the pocket.
- Costs: half the layer-1 median relative spread on each leg traded (open, close-out); no cost at cash settlement.
- **Ownership**: dividends stay with A; B owns the pocket (premiums, close-outs, settlements, fees, interest). `frais_options` is a memo column, already deducted from `poche_cash`.
- **IS of a hedged model** = A's IS − B's hedge gain at the end of execution (bps of the initial block). After execution the pocket keeps earning interest until the end of the 252-session window (`hedge_value_end_*`), for the wealth comparison.

## Outputs

| File | Content |
| --- | --- |
| `couche2_hedge_windows_AAPL.csv` | one row per window × horizon × schedule × model × scenario: hedge gain, premiums, fees, rolls, ITM settlements |
| `couche2_hedge_summary_AAPL.csv` | means, medians, dispersion by split / schedule / horizon / model / scenario |
| `couche2_is_frontier_AAPL.csv` | E[IS], sd, ES 95 / 99 % and E + λ Var, unhedged vs M4 vs M5 (needs A's file) |
| `hedge_daily/*.csv` | B exchange files `date, actions_restantes, valeur_options, poche_cash, frais_options` (central scenario; `--all-daily` for all) |
| `couche2_hedge_gain_AAPL.png`, `couche2_frontier_AAPL.png` | figures |

## Checks

- Under fair pricing (priced vol = realised vol, no costs), the mean gain over 600 simulated paths is zero within three standard errors (test `test_fair_pricing_gives_zero_mean_gain`): the engine has no built-in bias, so historical gains measure the implied/realised vol gap, the skew and the costs.
- Monthly 85 % puts only pay the part of each month's fall beyond 15 %: a slow decline is poorly protected (test `test_m4_pays_off_in_crash`).

## Limits to report

Theoretical prices from a proxy, not historical quotes; today's skew applied to the past as a scenario; European pricing of American options; overlapping windows; same spread in calm and stressed markets.

## To decide with A at the end of layer 2

1. Whether the frontier uses the gain at the end of execution (IS) or the end-of-window value (wealth).
2. Whether M3+ / M3-R schedules are also hedged (easy to add: pass their sales to `simulate`).
3. Which λ values to show for the Almgren–Chriss criterion.
