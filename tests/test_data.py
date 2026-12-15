import pandas as pd
import pytest

from condo import demo, transactions, ura
from condo.analysis import Listing, analyse
from condo.finance import Purchase, projected_price
from condo.transactions import Source

URA_PAYLOAD = [
    {
        "project": "TEST TOWERS",
        "street": "TEST ROAD",
        "x": "28983.788",
        "y": "33554.5",
        "marketSegment": "RCR",
        "transaction": [
            {"area": "100", "floorRange": "06-10", "noOfUnits": "1", "contractDate": "0324", "typeOfSale": "3",
             "price": "1800000", "propertyType": "Condominium", "district": "05", "typeOfArea": "Strata", "tenure": "Freehold"},
            {"area": "900", "floorRange": "-", "noOfUnits": "12", "contractDate": "0324", "typeOfSale": "1",
             "price": "30000000", "propertyType": "Condominium", "district": "05", "typeOfArea": "Strata", "tenure": "Freehold"},
        ],
    }
]


def test_parse_ura_payload():
    df = transactions.normalize(ura.parse_projects(URA_PAYLOAD))
    assert len(df) == 1  # the 12-unit bulk deal is dropped
    row = df.iloc[0]
    assert row.contract_date == pd.Timestamp("2024-03-01")
    assert row.type_of_sale == "Resale"
    assert row.psf == pytest.approx(1_800_000 / (100 * 10.7639))
    assert 1.2 < row.lat < 1.5 and 103.6 < row.lon < 104.1


def test_csv_import(tmp_path):
    path = tmp_path / "ura.csv"
    path.write_text(
        'Project Name,Street Name,Property Type,Postal District,Market Segment,Tenure,Type of Sale,'
        'No. of Units,Transacted Price ($),Area (SQFT),Floor Level,Sale Date\n'
        'A,B,Condominium,9,CCR,Freehold,Resale,1,"2,500,000",1076.39,06 to 10,Mar-24\n'
    )
    df = transactions.normalize(ura.read_csv(path))
    assert len(df) == 1
    assert df.iloc[0].district == "09"
    assert df.iloc[0].area_sqm == pytest.approx(100, rel=1e-4)
    assert df.iloc[0].contract_date == pd.Timestamp("2024-03-01")


def test_store_is_idempotent(tmp_path, monkeypatch):
    monkeypatch.setenv("CONDO_DATA_DIR", str(tmp_path))
    first = transactions.save(demo.generate(), Source.DEMO)
    second = transactions.save(demo.generate(), Source.DEMO)
    assert len(first) == len(second) > 0


def test_end_to_end_on_demo_data():
    df = transactions.normalize(demo.generate())
    project = "DEMO Tampines Grove"
    p = Purchase(price=1_400_000, downpayment=350_000, annual_interest_rate=0.028, holding_years=5)
    result = analyse(df, Listing(project, 1_400_000, 1_000), p)

    assert result.growth is not None and result.growth.level == "project"
    assert -0.1 < result.growth.mean < 0.15
    assert result.assumed_growth == result.growth.mean
    assert not result.comps.empty and (result.comps.project == project).all()
    assert 0 <= result.sim.probability_of_profit <= 1
    assert result.outcome.sale_price == pytest.approx(projected_price(1_400_000, result.growth.mean, 60))
    assert len(result.verdict.signals) == 4
    assert result.verdict.score == sum(s.score for s in result.verdict.signals)


def test_growth_override_moves_the_base_case_not_the_history():
    df = transactions.normalize(demo.generate())
    p = Purchase(price=1_400_000, downpayment=350_000, annual_interest_rate=0.028, holding_years=5)
    base = analyse(df, Listing("DEMO Tampines Grove", 1_400_000, 1_000), p)
    bull = analyse(df, Listing("DEMO Tampines Grove", 1_400_000, 1_000), p, growth_override=0.10)
    assert bull.growth == base.growth
    assert bull.assumed_growth == 0.10
    assert bull.outcome.net_profit > base.outcome.net_profit
    assert bull.sim.probability_of_profit > base.sim.probability_of_profit


def test_unknown_project_still_gets_a_market_level_analysis():
    df = transactions.normalize(demo.generate())
    p = Purchase(price=1_400_000, downpayment=350_000, annual_interest_rate=0.028, holding_years=5)
    result = analyse(df, Listing(None, 1_400_000, 1_000), p)
    assert result.comps.empty
    assert result.growth.level == "whole market"


@pytest.mark.parametrize(
    "header, row, area_sqm",
    [
        ("Project Name,Transacted Price ($),Area (SQM),Sale Date,Postal District", 'A,"1,200,000",90,Mar-24,D09', 90),
        ("project,price,area_sqft,contract_date,district", "A,1200000,1076.39,01/03/2024,9", 100),
        ("PROJECT NAME,TRANSACTED PRICE,AREA SQM,DATE OF SALE,DISTRICT", "A,$1200000,90,Mar-24,09", 90),
    ],
)
def test_read_csv_accepts_header_variants(tmp_path, header, row, area_sqm):
    path = tmp_path / "x.csv"
    path.write_text(f"{header}\n{row}\n")
    df = transactions.normalize(ura.read_csv(path))
    assert len(df) == 1
    assert df.price[0] == 1_200_000
    assert df.area_sqm[0] == pytest.approx(area_sqm, rel=1e-4)
    assert df.contract_date[0] == pd.Timestamp("2024-03-01")
    assert df.district[0] == "09"


def test_read_csv_skips_bulk_deals(tmp_path):
    path = tmp_path / "x.csv"
    path.write_text("Project,Price,Area SQM,Sale Date,No. of Units\nA,1000000,90,Mar-24,1\nB,9000000,900,Mar-24,12\n")
    assert ura.read_csv(path).project.tolist() == ["A"]


def test_read_csv_refuses_ambiguous_columns(tmp_path):
    path = tmp_path / "x.csv"
    path.write_text("Project,Price,Transacted Price ($),Area SQM,Sale Date\nA,1,2,90,Mar-24\n")
    with pytest.raises(ValueError, match="several columns"):
        ura.read_csv(path)


def test_read_csv_without_required_columns_says_which_are_missing(tmp_path):
    path = tmp_path / "x.csv"
    path.write_text("Project,Price\nA,1\n")
    with pytest.raises(ValueError, match="missing required columns"):
        transactions.normalize(ura.read_csv(path))
