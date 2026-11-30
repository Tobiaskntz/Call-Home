# Shared conventions

- USD, before taxes. Initial block: 10 times trailing 20-day ADV at the start of each window. Use observations known before execution.
- Daily sales at closing price net of modeled impact. Compare immediate sale (theoretical stress benchmark), TWAP, and Almgren–Chriss-shaped schedules (kappa*T = 1 or 3). The square-root impact model and classical linear-impact analytical optimum differ; do not claim the latter is optimal under the former.
- Data: 2010–2025; monthly window starts 2012–2024; horizons 21, 63, 126, 252 trading days. Exclude windows without sufficient history or future observations.
- Stock price and dividends must be consistent with strike and share units, including splits. ETF total returns use adjusted prices. Reinvestment 60% ACWI / 40% AGG, monthly rebalancing.
- Options: theoretical cash settlement, monthly renewal, proportional close-out as shares are sold. Current option chain/skew is a scenario assumption, not historical information. Account for bid–ask and residual premiums.
- Separate execution shortfall from final reinvested wealth. Do not double-count dividends, premiums, cash interest or fees.
- Normalize reported IS and its decomposition by initial block value in basis points. Positive IS is a cost. Historical windows overlap; report this limitation.
- Calibration 2012–2017; validation 2019–2024; omit 2018 starts. Ensure no overlapping outcome periods across sets.

## Exchange files
One CSV per model, horizon, schedule and window. Dates ISO YYYY-MM-DD. Monetary columns in USD; shares in share units. Decide initial row, execution/valuation timing, daily versus cumulative flows, and exact cash ownership together before implementation.

A (execution): date,actions_restantes,produit_ventes_net,cout_impact,valeur_etf

B (hedging): date,actions_restantes,valeur_options,poche_cash,frais_options

Use deterministic file names including ticker, model, horizon, schedule, start date, and scenario. Agree a single owner for dividends and cash interest before integrating. The above schemas are initial contracts, not completed implementations.

## Models
M1 immediate sale; M2 TWAP; M3 Almgren–Chriss-shaped; M4 protective put; M5 rolling zero-cost collar; M5* optimized constant strike; M6 dynamic collar; M7 optional adaptive execution.

No real historical option quotes or transaction-level impact data are supplied by this scaffold.
