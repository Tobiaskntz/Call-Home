"""Option-side assumptions (Person B). Shared parameters stay in config/parameters.py.

These are proposals to validate together at the end of layer 1.
"""

# Target maturities for today's chain, in calendar days (~1, 3, 6 and 12 months).
TARGET_EXPIRY_DAYS = (30, 91, 182, 365)

# Chain cleaning
CHAIN_MIN_BID = 0.05          # USD; drop quotes with no real bid
CHAIN_MAX_REL_SPREAD = 0.50   # drop quotes whose (ask - bid) / mid exceeds 50 %

# Moneyness (K / S) ranges
SKEW_FIT_MONEYNESS = (0.70, 1.30)  # quotes used to fit the smile
SPREAD_MONEYNESS = (0.75, 1.25)    # quotes used for spread statistics and strike steps

# Skew scenarios: multipliers of today's fitted smile shape (slope and curvature).
SKEW_SCENARIOS = {"faible": 0.5, "central": 1.0, "fort": 1.5}

# Historical implied-vol proxy
VOL_WINDOW = 63                     # ~3 months of trading days
FIXED_VOL_PREMIA = (0.0, 0.10, 0.20)

# Contracts and costs
CONTRACT_SIZE = 100
COMMISSION_PER_CONTRACT = 0.0      # USD; set e.g. 0.65 for a retail broker
FRACTIONAL_CONTRACTS = True        # theoretical cash settlement: allow fractional contracts

# Layer 2 fallbacks, used only if layer-1 results (results/csv/socle1_*_{TICKER}_*.csv)
# are missing. Placeholders of the right order of magnitude for a 1-month AAPL smile;
# replace with the measured values by running scripts/socle1_options.py first.
FALLBACK_SMILE = {"faible": (-0.125, 0.30), "central": (-0.25, 0.60), "fort": (-0.375, 0.90)}
FALLBACK_REL_SPREAD = {"put": 0.05, "call": 0.05}
FALLBACK_STEP_PCT = 0.02
LAYER2_TARGET_DAYS = 30   # layer-1 maturity whose smile, spreads and strike step are used
