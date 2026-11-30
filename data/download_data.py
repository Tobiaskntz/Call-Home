"""Download daily market data for the Call-Home project."""

from pathlib import Path

import pandas as pd
import yfinance as yf

from config.parameters import (
    TICKER,
    DATA_START,
    DATA_END,
    EQUITY_ETF,
    BOND_ETF,
    RISK_FREE_TICKER,
    VIX_TICKER,
    MARKET_TICKER,
)


def download_market_data():
    """Export one CSV per ticker using the shared configuration."""
    if not TICKER:
        raise ValueError("Set TICKER in config/parameters.py first.")

    # DATA_END is inclusive in our config; Yahoo's end date is exclusive.
    end_exclusive = (
        pd.Timestamp(DATA_END) + pd.Timedelta(days=1)
    ).strftime("%Y-%m-%d")

    tickers = list(dict.fromkeys([
        TICKER, EQUITY_ETF, BOND_ETF,
        RISK_FREE_TICKER, VIX_TICKER, MARKET_TICKER,
    ]))

    output_dir = Path(__file__).resolve().parent / "raw"
    output_dir.mkdir(parents=True, exist_ok=True)

    for ticker in tickers:
        stock = yf.Ticker(ticker)
        data = stock.history(
            start=DATA_START,
            end=end_exclusive,
            interval="1d",
            auto_adjust=False,
            actions=True,
        )

        if data.empty:
            raise ValueError(f"No data available for {ticker}")

        # Preserve local trading dates without timezone offsets in the CSV.
        data.index = pd.DatetimeIndex(data.index).tz_localize(None)
        data.index.name = "Date"
        data.to_csv(output_dir / f"{ticker}.csv")
        print(f"{ticker}: {len(data)} observations downloaded")


if __name__ == "__main__":
    download_market_data()
