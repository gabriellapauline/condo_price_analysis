from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from condo.transactions import Source
from condo import demo, geo, transactions, ura

APP = str(Path(__file__).parents[1] / "app" / "streamlit_app.py")


@pytest.fixture
def demo_store(tmp_path, monkeypatch):
    monkeypatch.setenv("CONDO_DATA_DIR", str(tmp_path))
    transactions.save(demo.generate(), Source.DEMO)


def test_empty_store_points_to_data_tab(tmp_path, monkeypatch):
    monkeypatch.setenv("CONDO_DATA_DIR", str(tmp_path))
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert any("No transactions yet" in i.value for i in at.info)


def test_analyse_unit_on_demo_data(demo_store):
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    at.selectbox[0].select("DEMO Tampines Grove").run()
    assert not at.exception
    verdicts = [h.value for h in at.subheader]
    assert any(v.split(" ", 1)[1] in {"Favourable", "Marginal", "Unfavourable"} for v in verdicts if " " in v)
    labels = [m.label for m in at.metric]
    assert "Chance of profit" in labels and "Breakeven growth" in labels


def test_ltv_warning_names_cap_and_reason(demo_store):
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.selectbox[0].select("DEMO Tampines Grove")
    at.selectbox[2].select(2)  # 2nd property
    at.run()
    assert not at.exception
    text = " ".join(w.value for w in at.warning)
    assert "45% cap" in text and "second housing loan" in text


def test_inputs_survive_changing_price_and_project(demo_store):
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.number_input(key="downpayment").set_value(500_000).run()
    at.number_input(key="growth").set_value(4.5).run()
    at.number_input(key="price").set_value(2_000_000).run()
    at.selectbox[0].select("DEMO Tampines Grove").run()
    assert not at.exception
    assert at.number_input(key="downpayment").value == 500_000
    assert at.number_input(key="growth").value == 4.5


def test_growth_outside_input_range_does_not_crash(tmp_path, monkeypatch):
    monkeypatch.setenv("CONDO_DATA_DIR", str(tmp_path))
    months = pd.date_range("2020-01-01", periods=48, freq="MS")
    rows = [
        {"project": "BOOM", "district": "05", "market_segment": "RCR", "property_type": "Condominium",
         "area_sqm": 100.0, "price": 1_000_000 * 1.6 ** (i / 12), "contract_date": m, "floor_range": "06-10"}
        for i, m in enumerate(months) for _ in range(3)
    ]
    transactions.save(pd.DataFrame(rows), Source.DEMO)
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.selectbox[0].select("BOOM").run()
    assert not at.exception


def _click(at, label):
    next(b for b in at.button if b.label == label).click()


def test_data_tab_outcome_survives_the_rerun(tmp_path, monkeypatch):
    monkeypatch.setenv("CONDO_DATA_DIR", str(tmp_path))
    at = AppTest.from_file(APP, default_timeout=60).run()
    _click(at, "Load demo data")
    at.run()
    assert any("Demo data loaded" in s.value for s in at.success)


def test_failed_ura_fetch_is_shown(tmp_path, monkeypatch):
    monkeypatch.setenv("CONDO_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("URA_ACCESS_KEY", raising=False)

    def boom(key, progress=None):
        raise RuntimeError("bad key")

    monkeypatch.setattr(ura, "fetch_all", boom)
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.text_input[0].set_value("abc").run()
    _click(at, "Fetch from URA")
    at.run()
    assert any("URA fetch failed: bad key" in e.value for e in at.error)


def test_env_ura_key_is_not_sent_to_the_browser(tmp_path, monkeypatch):
    monkeypatch.setenv("CONDO_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("URA_ACCESS_KEY", "secret-key-123")
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert not any(t.label == "URA access key" for t in at.text_input)
    rendered = " ".join(str(e.value) for e in at.main if hasattr(e, "value"))
    assert "secret-key-123" not in rendered
    assert any("Key configured from environment" in c.value for c in at.caption)


def test_geocoder_is_not_called_again_on_rerun(demo_store, monkeypatch):
    calls = []

    def fake_geocode(query, limit=5):
        calls.append(query)
        return [geo.Place("Somewhere", "1 Somewhere Road", "000000", 1.30, 103.80)]

    monkeypatch.setattr(geo, "geocode", fake_geocode)
    monkeypatch.setattr(geo, "nearby_amenities", lambda lat, lon, radius_m=1500: pd.DataFrame(
        columns=["category", "name", "lat", "lon", "distance_m"]))
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.text_input(key="location_query").set_value("unique query for cache test").run()
    at.number_input(key="price").set_value(1_600_000).run()
    at.number_input(key="price").set_value(1_700_000).run()
    assert not at.exception
    assert calls == ["unique query for cache test"]


def test_market_tab_handles_one_month_of_sales_with_unknown_segment(tmp_path, monkeypatch):
    monkeypatch.setenv("CONDO_DATA_DIR", str(tmp_path))
    rows = [{"project": f"P{i}", "district": "05", "market_segment": None if i % 2 else "OCR", "property_type": "Condominium",
             "type_of_sale": "Resale", "area_sqm": 100.0, "price": 1_500_000.0, "contract_date": pd.Timestamp("2025-03-01")}
            for i in range(6)]
    transactions.save(pd.DataFrame(rows), Source.DEMO)
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert dict((m.label, m.value) for m in at.metric)["Transactions"] == "6"


def test_pasting_a_listing_fills_the_form(demo_store):
    text = (Path(__file__).parent / "fixtures" / "propertyguru_forest_woods.txt").read_text()
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.text_area(key="listing_text").input(text)
    at.button[0].click().run()
    assert not at.exception
    assert at.number_input(key="price").value == 1_200_000
    assert at.number_input(key="area").value == 603
    assert at.number_input(key="rent").value == 3_000
    assert at.number_input(key="downpayment").value == 300_000
    assert any("2 bed" in s.value and "District 19" in s.value for s in at.success)
    # Forest Woods is not in the demo data, so the user is told to pick the project.
    assert any("project with sales data" in w.value for w in at.warning)
    assert not any("Session State API" in w.value for w in at.warning)
