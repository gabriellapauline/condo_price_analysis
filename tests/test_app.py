from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from condo import demo, transactions

APP = str(Path(__file__).parents[1] / "app" / "streamlit_app.py")


@pytest.fixture
def demo_store(tmp_path, monkeypatch):
    monkeypatch.setenv("CONDO_DATA_DIR", str(tmp_path))
    transactions.save(demo.generate(), replace_source="demo")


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
