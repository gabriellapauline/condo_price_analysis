import numpy as np
import pandas as pd
import pytest

from condo import market, transactions
from condo.finance import Purchase


def sales(project, months, *, district="05", segment="RCR", ptype="Condominium", psf=1000.0, per_month=3,
          start="2020-01-01", area_sqm=100.0):
    """Monthly sales; psf may be a number or a function of the month index."""
    rows = []
    for i, month in enumerate(pd.date_range(start, periods=months, freq="MS")):
        level = psf(i) if callable(psf) else psf
        for _ in range(per_month):
            rows.append({"project": project, "district": district, "market_segment": segment, "property_type": ptype,
                         "area_sqm": area_sqm, "price": level * area_sqm * transactions.SQFT_PER_SQM, "contract_date": month})
    return transactions.normalize(pd.DataFrame(rows))


def rising(rate):
    return lambda i: 1000.0 * (1 + rate) ** (i / 12)


def test_growth_recovers_a_steady_trend():
    g = market.growth_estimate(sales("A", 60, psf=rising(0.04)), "A")
    assert g.level == "project"
    assert g.mean == pytest.approx(0.04, abs=0.005)
    assert g.std < 0.01


def test_pooled_median_is_not_swung_by_a_thin_quarter():
    # Flat 1000 psf, but one quarter has only a single outlier sale at 3000. Averaging
    # quarterly medians would read that as a 60% jump; pooling the year does not.
    flat = sales("A", 60, psf=1000.0, per_month=4)
    outlier = flat[flat.contract_date.dt.to_period("Q") != pd.Period("2022Q2")]
    spike = sales("A", 1, psf=3000.0, per_month=1, start="2022-04-01")
    g = market.growth_estimate(pd.concat([outlier, spike], ignore_index=True), "A")
    assert abs(g.mean) < 0.01 and g.std < 0.02


def test_falls_back_project_to_district_to_segment_to_market():
    thin = sales("THIN", 6, district="05", segment="RCR")
    district_peer = sales("PEER", 48, district="05", segment="RCR", psf=rising(0.02))
    segment_peer = sales("SEG", 48, district="09", segment="RCR", psf=rising(0.03))
    market_peer = sales("OTHER", 48, district="18", segment="OCR", psf=rising(0.05))

    assert market.growth_estimate(pd.concat([thin, district_peer, segment_peer, market_peer]), "THIN").level == "district 05"
    assert market.growth_estimate(pd.concat([thin, segment_peer, market_peer]), "THIN").level == "RCR"
    assert market.growth_estimate(pd.concat([thin, market_peer]), "THIN").level == "whole market"
    assert market.growth_estimate(thin, "THIN") is None


def test_growth_uses_only_the_projects_property_type():
    condo = sales("C", 48, ptype="Condominium", psf=rising(0.02), per_month=1, district="05")
    thin = sales("THIN", 6, ptype="Condominium", district="05")
    apartments = sales("APT", 48, ptype="Apartment", psf=rising(0.10), district="05")
    g = market.growth_estimate(pd.concat([thin, condo, apartments]), "THIN")
    assert g.mean == pytest.approx(0.02, abs=0.005)


def test_latest_row_decides_district_even_when_data_is_unsorted():
    old = sales("MOVED", 6, district="01", start="2020-01-01")
    new = sales("MOVED", 6, district="05", start="2024-01-01")
    d01 = sales("P01", 48, district="01", psf=rising(0.01))
    d05 = sales("P05", 48, district="05", psf=rising(0.06))
    df = pd.concat([new, old, d01, d05], ignore_index=True)  # newest rows come first
    df = df.sample(frac=1, random_state=1)
    g = market.growth_estimate(df, "MOVED")
    assert g.level == "district 05"
    assert g.mean > 0.03  # district 05 trend, not district 01's 1%


def test_comparables_window_and_size_tolerance():
    df = pd.concat([
        sales("A", 1, start="2025-12-01", area_sqm=100),  # 1076 sqft, recent, in size
        sales("A", 1, start="2025-06-01", area_sqm=100),  # inside 24 months
        sales("A", 1, start="2023-06-01", area_sqm=100),  # outside 24 months
        sales("A", 1, start="2025-12-01", area_sqm=140),  # too big
        sales("A", 1, start="2025-12-01", area_sqm=60),  # too small
        sales("B", 1, start="2025-12-01", area_sqm=100),  # other project
    ], ignore_index=True)
    got = market.comparables(df, "A", area_sqft=1076.0)
    assert len(got) == 6  # 3 sales per month row-group: only the two in-window, in-size months
    assert set(got.project) == {"A"}
    assert got.contract_date.min() == pd.Timestamp("2025-06-01")
    assert got.area_sqft.between(1076 * 0.75, 1076 * 1.25).all()
    assert got.contract_date.is_monotonic_increasing
    wide = market.comparables(df, "A", area_sqft=1076.0, size_tolerance=0.5)
    assert len(wide) == 12  # now 140 and 60 sqm fit (1507 and 646 sqft)
    short = market.comparables(df, "A", area_sqft=1076.0, months=3)
    assert set(short.contract_date) == {pd.Timestamp("2025-12-01")}


def test_simulation_with_no_volatility_is_deterministic_growth():
    p = Purchase(price=1_000_000, downpayment=250_000, annual_interest_rate=0.03, holding_years=3)
    sim = market.simulate(p, 0.05, 0.0, runs=100)
    assert sim.sale_prices == pytest.approx(1_000_000 * 1.05**3)


def test_simulation_spread_follows_std_and_handles_part_years():
    p = Purchase(price=1_000_000, downpayment=250_000, annual_interest_rate=0.03, holding_years=2.5)
    narrow = market.simulate(p, 0.03, 0.01, runs=2_000)
    wide = market.simulate(p, 0.03, 0.10, runs=2_000)
    assert wide.sale_prices.std() > 5 * narrow.sale_prices.std()
    assert np.median(narrow.sale_prices) == pytest.approx(1_000_000 * 1.03**2.5, rel=0.01)
