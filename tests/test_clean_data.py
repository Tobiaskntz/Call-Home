import numpy as np
import pandas as pd
import pytest
from data.clean_data import build_dataset, load_series
from config.parameters import TICKER, EQUITY_ETF, BOND_ETF, RISK_FREE_TICKER, VIX_TICKER, MARKET_TICKER


@pytest.fixture
def raw(tmp_path):
    dates = pd.bdate_range('2020-01-01', periods=40, name='Date')
    p = np.linspace(100, 120, len(dates))
    stock = pd.DataFrame({'Close': p, 'Adj Close': p, 'Volume': np.arange(100,140), 'Dividends': 0., 'Stock Splits': 0.}, index=dates)
    stock.loc[dates[25], 'Stock Splits'] = 4.
    stock.to_csv(tmp_path / f'{TICKER}.csv')
    for ticker in (EQUITY_ETF, BOND_ETF):
        pd.DataFrame({'Adj Close': p}, index=dates).to_csv(tmp_path / f'{ticker}.csv')
    for ticker in (VIX_TICKER, MARKET_TICKER):
        pd.DataFrame({'Close': p}, index=dates).to_csv(tmp_path / f'{ticker}.csv')
    rate = pd.DataFrame({'Close': np.arange(40) / 100 + 1}, index=dates)
    rate.drop(dates[[10,11]]).to_csv(tmp_path / f'{RISK_FREE_TICKER}.csv')
    return tmp_path, dates


def test_alignment_and_no_lookahead(raw):
    path, dates = raw
    df, audit = build_dataset(path)
    assert len(df) == 40
    assert df.loc[dates[10], 'irx_pct'] == df.loc[dates[9], 'irx_pct']
    assert len(audit['series']['rate']['rate_fill_dates']) == 2
    assert np.isnan(df.loc[dates[19], 'adv_20'])
    assert df.loc[dates[20], 'adv_20'] == np.mean(np.arange(100,120))
    assert np.isnan(df.loc[dates[20], 'vol_daily_20'])
    assert df.loc[dates[21], 'vol_daily_20'] == pytest.approx(df['stock_total_log_return'].iloc[1:21].std())
    assert df.loc[dates[25], 'stock_close'] == pytest.approx(np.linspace(100,120,40)[25])
    assert audit['splits'][dates[25].strftime('%Y-%m-%d')] == 4
    assert df.loc[dates[21], 'risk_free_cc_prev'] == df.loc[dates[20], 'risk_free_cc']


def test_missing_etf_fails(raw):
    path, dates = raw
    file = path / f'{EQUITY_ETF}.csv'
    df = pd.read_csv(file).drop(index=10)
    df.to_csv(file, index=False)
    with pytest.raises(ValueError, match='equity: missing'):
        build_dataset(path)


def test_duplicates(tmp_path):
    f = tmp_path / 'series.csv'
    f.write_text('Date,Close\n2020-01-01,10\n2020-01-01,10\n')
    df, audit = load_series(f, ['Close'])
    assert len(df) == 1 and audit['identical_duplicates_removed'] == 1
    f.write_text('Date,Close\n2020-01-01,10\n2020-01-01,11\n')
    with pytest.raises(ValueError, match='conflicting duplicate'):
        load_series(f, ['Close'])
