from io import BytesIO

import pandas as pd
import pytest

from condo import demo, transactions, ura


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


def test_identical_sales_are_kept_as_separate_rows():
    transactions.save(pd.concat([sales("csv"), sales("csv")]))
    assert len(transactions.load()) == 2


def test_refreshing_a_replace_source_replaces_it():
    transactions.save(sales("ura"), replace_source="ura")
    transactions.save(sales("ura", price=2_000_000.0), replace_source="ura")
    assert transactions.load().price.tolist() == [2_000_000.0]


CSV = (
    "Project Name,Street Name,Property Type,Postal District,Market Segment,Tenure,Type of Sale,"
    "No. of Units,Transacted Price ($),Area (SQM),Floor Level,Sale Date\n"
    'A,B,Condominium,9,CCR,Freehold,Resale,1,"2,500,000",100,06 to 10,Mar-24\n'
).encode()


def test_importing_the_same_csv_twice_is_a_noop():
    assert transactions.import_once(CSV, ura.read_csv) == 1
    assert transactions.import_once(CSV, ura.read_csv) is None
    assert len(transactions.load()) == 1


def test_a_different_csv_is_still_imported():
    transactions.import_once(CSV, ura.read_csv)
    other = CSV.replace(b"2,500,000", b"2,600,000")
    assert transactions.import_once(other, ura.read_csv) == 1
    assert len(transactions.load()) == 2


def test_ura_data_is_authoritative_inside_its_date_range():
    inside = sales("csv", contract_date=pd.Timestamp("2024-03-01"), price=1.0e6)
    outside = sales("csv", contract_date=pd.Timestamp("2023-01-01"), price=2.0e6)
    api = pd.concat([sales("ura", contract_date=pd.Timestamp("2024-01-01")), sales("ura", contract_date=pd.Timestamp("2024-06-01"))])
    transactions.save(pd.concat([inside, outside]))
    transactions.save(api, replace_source="ura")
    seen = transactions.load()
    assert sorted(seen[seen.source == "csv"].price) == [2.0e6]
    assert (seen.source == "ura").sum() == 2
    transactions.remove_source("ura")  # CSV rows come back once the API data is gone
    assert len(transactions.load()) == 2


@pytest.mark.parametrize(
    "raw, expected",
    [("06 to 10", "06-10"), ("6-10", "06-10"), ("06-10", "06-10"), ("B1 to B5", "B1-B5"), ("-", None), (None, None), ("garbage", None)],
)
def test_floor_range_has_one_format(raw, expected):
    got = transactions.normalize_floor_range(raw)
    assert (pd.isna(got) if expected is None else got == expected)


def test_both_parsers_agree_on_floor_range():
    api = transactions.normalize(ura.parse_projects([{
        "project": "T", "x": "28983.788", "y": "33554.5", "marketSegment": "RCR",
        "transaction": [{"area": "100", "floorRange": "06-10", "noOfUnits": "1", "contractDate": "0324",
                         "typeOfSale": "3", "price": "1800000", "propertyType": "Condominium", "district": "05"}]}]))
    csv = transactions.normalize(ura.read_csv(BytesIO(CSV)))
    assert api.floor_range[0] == csv.floor_range[0] == "06-10"
