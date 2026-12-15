import pandas as pd
import pytest

from condo import demo, transactions


@pytest.fixture(autouse=True)
def store_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("CONDO_DATA_DIR", str(tmp_path))
    return tmp_path


def sales(source, **kw):
    row = {"project": "P", "street": "S", "district": "05", "area_sqm": 100.0, "price": 1_000_000.0,
           "contract_date": pd.Timestamp("2024-03-01"), "floor_range": "06-10", "source": source}
    return pd.DataFrame([row | kw])


def test_remove_source_keeps_the_other_sources():
    transactions.save(demo.generate(), replace_source="demo")
    transactions.save(sales("csv"))
    left = transactions.remove_source("demo")
    assert set(left.source) == {"csv"}
    assert set(transactions.load().source) == {"csv"}


def test_remove_only_source_leaves_a_loadable_empty_store():
    transactions.save(demo.generate(), replace_source="demo")
    assert transactions.remove_source("demo").empty
    assert transactions.load().empty


def test_failed_write_leaves_the_existing_store_intact(monkeypatch):
    transactions.save(sales("csv"))
    before = transactions.load()

    def crash(self, path, *a, **kw):
        open(path, "wb").write(b"half a parquet fi")
        raise OSError("disk full")

    with monkeypatch.context() as m:
        m.setattr(pd.DataFrame, "to_parquet", crash)
        with pytest.raises(OSError):
            transactions.save(sales("csv", price=2_000_000.0))
    pd.testing.assert_frame_equal(transactions.load(), before)
