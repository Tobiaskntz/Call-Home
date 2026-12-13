import pytest
from execution.market_impact import estimate_sale, twap_snapshot


def test_known_sale_and_accounting():
    r = estimate_sale(100_000, 250, 1_000_000, .02, .5, fees_bps=2)
    assert r.participation == pytest.approx(.1)
    assert r.average_impact == pytest.approx(.01 * .1**.5)
    assert r.impact_cost == pytest.approx(25e6 * .01 * .1**.5)
    assert r.other_cost == pytest.approx(5000)
    assert r.net_proceeds + r.impact_cost + r.other_cost == pytest.approx(25e6)


def test_scaling_and_average_factor():
    a = estimate_sale(100, 20, 10_000, .02)
    b = estimate_sale(400, 20, 10_000, .02)
    c = estimate_sale(100, 20, 10_000, .02, average_factor=2/3)
    assert b.average_impact == pytest.approx(2*a.average_impact)
    assert b.impact_cost == pytest.approx(8*a.impact_cost)
    assert c.average_impact == pytest.approx(2/3*a.average_impact)
    assert c.peak_proxy == a.peak_proxy


def test_twap_cost_scaling():
    a = twap_snapshot(1000, 1, 20, 10_000, .02)
    b = twap_snapshot(1000, 4, 20, 10_000, .02)
    assert b['impact_cost_usd'] == pytest.approx(a['impact_cost_usd']/2)
    assert b['net_proceeds_usd'] == pytest.approx(20_000-b['impact_cost_usd'])


def test_flags_and_zero():
    assert estimate_sale(0, 20, 1000, .02).net_proceeds == 0
    assert estimate_sale(200, 20, 1000, .02).above_participation_limit
    with pytest.raises(ValueError, match='extrapolation'):
        estimate_sale(2000, 20, 1000, .02)
    assert estimate_sale(2000, 20, 1000, .02, allow_extrapolation=True).extrapolated


@pytest.mark.parametrize('args', [(-1,20,1000,.02), (1,0,1000,.02),
                                  (1,20,0,.02), (1,20,1000,-.02),
                                  (1,20,1000,float('nan'))])
def test_bad_inputs(args):
    with pytest.raises(ValueError):
        estimate_sale(*args)


def test_nonpositive_execution_price():
    with pytest.raises(ValueError, match='nonpositive'):
        estimate_sale(1000, 20, 1000, 1.0)
