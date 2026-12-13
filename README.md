# Call-Home — Equity Transition Management

Academic project: optimal liquidation of a concentrated US mid-cap equity position, balancing market impact and price risk, with an optional zero-cost collar.

## Workflow
- `feature/execution`: Person A — execution, reinvestment, backtests and metrics.
- `feature/options`: Person B — option pricing and hedging.
- `setup/project-structure`: shared starting point.
- `main`: reviewed, integrated work only.

## Local setup
```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
```

Select the stock together, then set TICKER in config/parameters.py.
The modules are initial scaffolding, not implemented models. See docs/conventions.md before coding.
Raw market data, generated results and secrets should not be committed.

Layer 1, options (Person B): `python -m scripts.socle1_options --ticker XXXX` — see docs/options_socle1.md.

Layer 2, options (Person B): `python -m scripts.couche2_hedging` — see docs/options_socle2.md.

Layer 3, options (Person B): `python -m scripts.couche3_hedging` — see docs/options_socle3.md.
