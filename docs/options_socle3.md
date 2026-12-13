# Layer 3 — Person B: M5*, M6, ratchet and binomial check

```bash
python -m scripts.couche3_hedging            # ~5-10 min; --quick for a smoke test
python -m pytest tests/test_layer3.py
```

Needs A's clean data and A's backtest file; B's layer-1 results if present (placeholders otherwise).

## Variants

| Variant | Rule | Selection |
| --- | --- | --- |
| M5* | Rolling zero-cost collar with a constant put ratio, grid 75 % … 95 % (step 2.5 %) | ratio minimising E[IS] + λ Var[IS] on calibration, per schedule and horizon |
| M6 | α_t = base + vol_addon·1[σ_t > threshold] + dd_addon·1[DD_t < −10 %] − rem_step·bucket(c_t); K_P = α_t S_t, call solved for zero cost | one rule per λ across schedules and horizons, minimising the mean improvement over the unhedged criterion scaled by the unhedged IS dispersion; grid of 36 rules (base 0.80/0.85/0.90, vol_addon 0/0.05/0.10, rem_step 0/0.05, dd_addon 0/0.05) |
| Ratchet | K_P,t = max(K_P,t−1, α_t S_t) on M5 85 % and on the chosen M6 rule | counts rolls where even an ATM call cannot finance the put, and the premium paid by the pocket |

- σ_t = implied-vol proxy at the roll; threshold = its median over 2012–2017 (fixed before validation). c_t = share of the block still held; DD_t = drawdown since arrival. α is bounded to [0.70, 1.00].
- λ ∈ {0, 1e−4, 1e−3} (IS in bps; λ = 1e−3 ≈ a strongly risk-averse seller).
- Calibration windows: 2012–2017 starts; validation: 2019–2024 starts, never used for selection.
- The illustrative rule of the plan (85/95, 80/90, 75/85 %) is `M6_illustrative`; it is reported but excluded from selection (it is also in the grid).

## Binomial check

Cox–Ross–Rubinstein tree (400 steps) on 300 random roll situations (2012–2024), 1-month zero-cost collar at the central skew. Early-exercise premium = American tree − European tree (same tree, no discretisation error); tree error = European tree − Black–Scholes.

## Outputs

`couche3_frontier_AAPL.csv` (all variants), `couche3_m5star_choice_AAPL.csv`, `couche3_m6_choice_AAPL.csv`, `couche3_out_of_sample_AAPL.csv` (validation: none, M5 85 %, M5*, M6 per λ), `couche3_ratchet_summary_AAPL.csv`, `couche3_skew_robustness_AAPL.csv`, `couche3_binomial_AAPL.csv`, `couche3_inputs_AAPL.json`; figures `couche3_m5star_criterion_AAPL.png`, `couche3_validation_frontier_AAPL.png`, `couche3_ratchet_AAPL.png`.

## First results (placeholder smile and spreads, to be re-run after layer 1)

- **λ = 1e−3 (risk-averse)**: M5* selects a 95 % put for every schedule and horizon; out of sample it has by far the lowest criterion (e.g. AC κT = 1, 252 sessions: 144 bps vs 1 249 unhedged).
- **λ ≤ 1e−4**: the unhedged schedule stays best in validation (2019–2024 rally); M5* picks 75–77.5 %, i.e. almost no protection.
- **Longer horizon**: with a 95 % collar, selling over 63 sessions dominates selling unhedged over 21 sessions, in calibration and validation (lower mean IS and lower ES 95 %).
- **M6** does not beat M5* at any λ out of sample.
- **Ratchet**: the floor cannot be financed at zero cost in 36–65 % of the 252-session windows; the pocket pays 140–570 bps on average.
- **Binomial**: early-exercise premium ≈ 0.08 % of the put (max 0.5 %), 0.05 % of the call; net collar effect ≈ 0 bps. Black–Scholes is an adequate approximation here.
