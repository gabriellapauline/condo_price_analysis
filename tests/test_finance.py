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
    ltv_cap,
    irr_annual,
    monthly_installment,
    outstanding_balance,
    profit_for_sale_prices,
    ssd_rate,
    projected_price,
)


def at_growth(p, growth):
    return evaluate(p, projected_price(p.price, growth, p.months))


def base(**kw):
    args = dict(price=1_500_000, downpayment=375_000, annual_interest_rate=0.03, holding_years=5)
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
    p0 = base(monthly_rent=4_000, monthly_maintenance=400, annual_property_tax=3_000)
    o = evaluate(p0, projected_price(p0.price, 0.03, p0.months))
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
    assert evaluate(p, projected_price(p.price, rate, p.months)).net_profit == pytest.approx(0, abs=1e-3)


def test_vectorised_profit_matches_evaluate():
    p = base(holding_years=2)
    prices = np.array([1.2e6, 1.6e6, 2.0e6])
    expected = [evaluate(p, sale_price=s).net_profit for s in prices]
    assert profit_for_sale_prices(p, prices) == pytest.approx(expected)


def test_selling_inside_ssd_window_costs_more():
    assert at_growth(base(holding_years=2), 0.03).ssd > 0
    assert at_growth(base(holding_years=5), 0.03).ssd == 0


def test_ltv_flag_and_validation():
    assert base(downpayment=300_000).ltv_exceeded
    assert not base().ltv_exceeded
    assert base(downpayment=375_000).min_cash_downpayment == pytest.approx(75_000)
    with pytest.raises(ValueError):
        base(downpayment=2_000_000)


def test_irr_is_finite_for_twenty_year_hold():
    o = at_growth(base(holding_years=20, monthly_rent=4_500), 0.05)
    assert o.net_profit > 0
    assert math.isfinite(o.annualized_return)
    assert 0 < o.annualized_return < 0.2


def test_irr_is_negative_not_nan_for_a_losing_sale():
    o = at_growth(base(), -0.03)
    assert o.net_profit < 0
    assert o.annualized_return < 0


def test_irr_is_nan_only_without_sign_change():
    assert math.isnan(irr_annual([-100.0, -5.0, -5.0]))
    assert irr_annual([-100.0] + [0.0] * 11 + [110.0]) == pytest.approx(0.10, abs=1e-6)


@pytest.mark.parametrize(
    "loans, tenure, age, ltv, min_cash",
    [
        (1, 30, 35, 0.75, 0.05),
        (2, 30, 35, 0.45, 0.25),
        (3, 25, 30, 0.35, 0.25),
        (5, 25, 30, 0.35, 0.25),
        (1, 35, 30, 0.55, 0.10),  # tenure over 30
        (1, 30, 40, 0.55, 0.10),  # age + tenure over 65
        (1, 25, 40, 0.75, 0.05),  # exactly 65 is still standard
        (2, 35, 30, 0.25, 0.25),
        (3, 30, 50, 0.15, 0.25),
    ],
)
def test_ltv_cap_follows_mas_table(loans, tenure, age, ltv, min_cash):
    cap = ltv_cap(loans, tenure, age)
    assert cap.ltv == ltv
    assert cap.min_cash_rate == min_cash


def test_second_property_needs_larger_downpayment():
    first = base(downpayment=375_000)  # 25% down on a 1.5m unit
    second = base(downpayment=375_000, nth_property=2)
    assert not first.ltv_exceeded
    assert second.ltv_exceeded
    assert second.min_downpayment == pytest.approx(1_500_000 * 0.55)
    assert "second" in second.ltv_limit.reason


def test_long_tenure_lowers_the_cap_and_says_why():
    p = base(downpayment=375_000, loan_tenure_years=35)
    assert p.ltv_exceeded
    assert p.ltv_limit.ltv == 0.55
    assert "tenure over 30" in p.ltv_limit.reason
    assert "age" in base(borrower_age=45).ltv_limit.reason


def test_cash_invested_includes_carrying_costs_net_of_rent():
    p = base(monthly_maintenance=400)
    o = at_growth(p, 0.03)
    expected = o.upfront_cash + o.monthly_installment * p.months + o.holding_costs
    assert o.cash_invested == pytest.approx(expected)
    assert o.roi == pytest.approx(o.net_profit / expected)
    assert o.cash_invested > o.upfront_cash


def test_cash_invested_never_drops_below_upfront_when_rent_covers_costs():
    o = at_growth(base(monthly_rent=20_000), 0.03)
    assert o.cash_invested == pytest.approx(o.upfront_cash)
    assert o.roi == pytest.approx(o.net_profit / o.upfront_cash)


def test_projected_price_compounds_by_months():
    assert projected_price(1_000_000, 0.10, 24) == pytest.approx(1_210_000)
    assert projected_price(1_000_000, 0.10, 0) == 1_000_000


def test_line_items_sum_to_net_profit():
    p = base(monthly_rent=3_000, monthly_maintenance=400, annual_property_tax=3_000, holding_years=3)
    o = at_growth(p, 0.04)
    items = dict(o.line_items())
    assert sum(items.values()) == pytest.approx(o.net_profit)
    assert items["Sale price"] > 0 > items["Downpayment"]
    assert items["Seller's stamp duty"] < 0  # sold inside the SSD window
    assert items["Rent received"] == pytest.approx(3_000 * 36)
