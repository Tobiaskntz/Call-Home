import numpy as np
import pandas as pd
import pytest
from data.exploratory_analysis import prepare_features, generate_eda, load_clean


@pytest.fixture
def clean():
    rng = np.random.default_rng(42)
    dates = pd.bdate_range('2020-01-01', periods=300, name='Date')
    price = 100 * np.exp(np.cumsum(rng.normal(0, .02, len(dates))))
    df = pd.DataFrame(index=dates)
    df['stock_close'] = df['stock_adj_close'] = price
    df['stock_volume'] = rng.integers(100, 1000, len(dates))
    df['stock_split'] = 0
    df['stock_total_log_return'] = np.log(df['stock_adj_close']).diff()
    df['equity_adj_close'] = price * .8
    df['bond_adj_close'] = price * .5
    df['adv_20'] = df['stock_volume'].rolling(20).mean().shift(1)
    df['vol_annual_20'] = df['stock_total_log_return'].rolling(20).std().shift(1) * np.sqrt(252)
    return df


def test_lag_and_block(clean):
    out = prepare_features(clean)
    i = 80
    assert out['vol_annual_63'].iloc[i] == pytest.approx(clean['stock_total_log_return'].iloc[i-63:i].std() * np.sqrt(252))
    assert out['dollar_adv_proxy'].iloc[i] == pytest.approx(clean['adv_20'].iloc[i] * clean['stock_close'].iloc[i-1])
    assert np.isnan(out['vol_annual_252'].iloc[252])


def test_outputs(clean, tmp_path):
    path = tmp_path / 'clean.csv'
    clean.to_csv(path)
    df = load_clean(path)
    summary = generate_eda(df, tmp_path / 'figures', tmp_path / 'csv', ticker='TEST')
    assert len(list((tmp_path / 'figures').glob('*.png'))) == 6
    assert (tmp_path / 'csv' / 'TEST_eda_summary.csv').is_file()
    assert summary.set_index('metric').loc['sessions', 'value'] == len(clean)
