import math

import numpy as np
import pytest

from condo.finance import (
    Purchase,
    Residency,
    absd_rate,
    breakeven_appreciation,
    bsd,
    evaluate,
    irr_annual,
    monthly_installment,
    outstanding_balance,
    profit_for_sale_prices,
    ssd_rate,
    with_appreciation,
)


def base(**kw):
    args = dict(price=1_500_000, downpayment=375_000, annual_interest_rate=0.03, holding_years=5, annual_appreciation=0.03)
    return Purchase(**(args | kw))


@pytest.mark.parametrize(
    "price, duty",
    [(180_000, 1_800), (1_000_000, 24_600), (1_500_000, 44_600), (3_000_000, 119_600), (4_000_000, 179_600)],
)
def test_bsd_matches_iras_bands(price, duty):
    assert bsd(price) == pytest.approx(duty)


def test_absd_by_profile():
    assert absd_rate(Residency.SC, 1) == 0
    assert absd_rate(Residency.SC, 2) == 0.20
    assert absd_rate(Residency.PR, 5) == 0.35
    assert absd_rate(Residency.FOREIGNER, 1) == 0.60


@pytest.mark.parametrize("years, rate", [(0.5, 0.16), (1, 0.16), (1.5, 0.12), (3, 0.08), (4, 0.04), (4.1, 0.0)])
def test_ssd_schedule(years, rate):
    assert ssd_rate(years) == rate


def test_mortgage_fully_repaid_at_tenure():
    assert outstanding_balance(1_000_000, 0.035, 25, 25 * 12) == pytest.approx(0, abs=1e-4)
    assert monthly_installment(1_000_000, 0.0, 25) == pytest.approx(1_000_000 / 300)


def test_cash_flows_sum_to_net_profit_and_reconcile():
    o = evaluate(base(monthly_rent=4_000, monthly_maintenance=400, annual_property_tax=3_000))
    assert sum(o.cash_flows) == pytest.approx(o.net_profit)
    p = base()
    expected = (
        o.sale_price - o.ssd - o.selling_costs - o.outstanding_loan
        - o.upfront_cash - o.monthly_installment * p.months
        + o.rental_income - o.holding_costs
    )
    assert o.net_profit == pytest.approx(expected)


def test_breakeven_growth_gives_zero_profit():
    p = base(monthly_rent=3_500)
    rate = breakeven_appreciation(p)
    assert evaluate(with_appreciation(p, rate)).net_profit == pytest.approx(0, abs=1e-3)


def test_vectorised_profit_matches_evaluate():
    p = base(holding_years=2)
    prices = np.array([1.2e6, 1.6e6, 2.0e6])
    expected = [evaluate(p, sale_price=s).net_profit for s in prices]
    assert profit_for_sale_prices(p, prices) == pytest.approx(expected)


def test_selling_inside_ssd_window_costs_more():
    assert evaluate(base(holding_years=2)).ssd > 0
    assert evaluate(base(holding_years=5)).ssd == 0


def test_ltv_flag_and_validation():
    assert base(downpayment=300_000).ltv_exceeded
    assert not base().ltv_exceeded
    with pytest.raises(ValueError):
        base(downpayment=2_000_000)


def test_irr_is_finite_for_twenty_year_hold():
    o = evaluate(base(holding_years=20, monthly_rent=4_500, annual_appreciation=0.05))
    assert o.net_profit > 0
    assert math.isfinite(o.annualized_return)
    assert 0 < o.annualized_return < 0.2


def test_irr_is_negative_not_nan_for_a_losing_sale():
    o = evaluate(base(annual_appreciation=-0.03))
    assert o.net_profit < 0
    assert o.annualized_return < 0


def test_irr_is_nan_only_without_sign_change():
    assert math.isnan(irr_annual([-100.0, -5.0, -5.0]))
    assert irr_annual([-100.0] + [0.0] * 11 + [110.0]) == pytest.approx(0.10, abs=1e-6)
