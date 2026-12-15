from pathlib import Path

import pytest

from condo.listing import match_project, parse_listing

KNOWN = ["THE SAIL @ MARINA BAY", "D'LEEDON", "TREASURE AT TAMPINES", "MARINA ONE RESIDENCES"]

PROPERTYGURU_STYLE = """
Home > Condos for Sale > D01 Boat Quay / Raffles Place
The Sail @ Marina Bay
2 Marina Boulevard, Singapore 018987
S$ 1,850,000
S$ 1,753 psf
Est. Mortgage S$ 5,960/mo
2 Beds  2 Baths  1,055 sqft
Condominium for sale
Tenure: 99-year Leasehold
Built: 2008
District D01
"""


def test_parses_core_fields_from_portal_text():
    d = parse_listing(PROPERTYGURU_STYLE, KNOWN)
    assert d.price == 1_850_000
    assert d.area_sqft == 1_055
    assert d.bedrooms == 2 and d.bathrooms == 2
    assert d.tenure == "99-year leasehold"
    assert d.built_year == 2008
    assert d.district == "01"
    assert d.postal == "018987"
    assert d.project == "THE SAIL @ MARINA BAY"
    assert d.missing == ()
    assert d.psf == pytest.approx(1_850_000 / 1_055)


def test_skips_psf_and_monthly_amounts_when_finding_price():
    text = "S$ 1,600 psf\nS$ 4,500 /mo\nAsking $2.38M\n1,206 sqft"
    d = parse_listing(text)
    assert d.price == 2_380_000
    assert d.area_sqft == 1_206


def test_converts_sqm_and_ignores_psf_area_phrases():
    d = parse_listing("$1,200,000\n$1,500 psf\n92 sqm")
    assert d.area_sqft == round(92 * 10.7639)


def test_project_from_listing_url_slug():
    text = "https://www.propertyguru.com.sg/listing/for-sale-treasure-at-tampines-24567890\n$1,350,000 1,001 sqft"
    d = parse_listing(text, KNOWN)
    assert d.project == "TREASURE AT TAMPINES"
    assert d.url_hint == "treasure at tampines"


def test_reports_what_it_could_not_find():
    d = parse_listing("Lovely unit, call now!", KNOWN)
    assert set(d.missing) == {"price", "area_sqft", "project"}


def test_project_match_prefers_longest_name_and_tolerates_typos():
    assert match_project("Marina One Residences, high floor", KNOWN + ["MARINA ONE"]) == "MARINA ONE RESIDENCES"
    assert match_project("Dleedon\nfor sale", KNOWN) == "D'LEEDON"
    assert match_project("Somewhere else entirely", KNOWN) is None


def test_real_propertyguru_page():
    """Text copied from a live PropertyGuru listing (agent details removed)."""
    text = (Path(__file__).parent / "fixtures" / "propertyguru_forest_woods.txt").read_text()
    nearby = ["IRWELL HILL RESIDENCES", "RIVERBANK AT FERNVALE", "THE TOPIARY", "SUNGLADE", "BOULEVARD 88"]
    d = parse_listing(text, ["FOREST WOODS", *nearby])
    assert d.project == "FOREST WOODS"
    assert d.price == 1_200_000
    assert d.area_sqft == 603
    assert (d.bedrooms, d.bathrooms) == (2, 1)
    assert d.tenure == "99-year leasehold"
    assert d.built_year == 2021
    assert d.district == "19"
    assert d.monthly_rent == 3_000
