import pandas as pd
import pytest

from condo.transactions import Source
from condo import demo, market, transactions, ura
from condo.finance import Purchase, evaluate, breakeven_appreciation, projected_price
from condo.recommend import recommend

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
    growth = market.growth_estimate(df, project)
    assert growth is not None and growth.level == "project"
    assert -0.1 < growth.mean < 0.15

    comps = market.comparables(df, project, area_sqft=1000)
    assert not comps.empty and (comps.project == project).all()

    p = Purchase(price=1_400_000, downpayment=350_000, annual_interest_rate=0.028, holding_years=5)
    sim = market.simulate(p, growth, runs=2_000)
    assert 0 <= sim.probability_of_profit <= 1
    verdict = recommend(evaluate(p, projected_price(p.price, growth.mean, p.months)), breakeven_appreciation(p), growth, sim, 1400, comps.psf.median(), len(comps))
    assert verdict.label in {"Favourable", "Marginal", "Unfavourable"}
    assert len(verdict.signals) == 4
