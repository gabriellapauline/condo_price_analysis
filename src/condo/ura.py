"""URA private residential transactions: the Data Service API and the website CSV export.

API access needs a free AccessKey from https://eservice.ura.gov.sg/maps/api/reg.html.
The API returns the last 5 years of caveated transactions in 4 batches by postal district.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from .geo import svy21_to_wgs84

BASE = "https://eservice.ura.gov.sg/uraDataService"
HEADERS = {"User-Agent": "condo-price-analysis/0.1"}
SALE_TYPES = {"1": "New Sale", "2": "Sub Sale", "3": "Resale"}


class URAError(RuntimeError):
    pass


def _get(url: str, headers: dict[str, str], params: dict | None = None) -> dict:
    resp = requests.get(url, headers={**HEADERS, **headers}, params=params, timeout=120)
    resp.raise_for_status()
    body = resp.json()
    if body.get("Status") != "Success":
        raise URAError(body.get("Message") or "URA request failed")
    return body


def get_token(access_key: str) -> str:
    return _get(f"{BASE}/insertNewToken/v1", {"AccessKey": access_key})["Result"]


def fetch_batch(access_key: str, token: str, batch: int) -> list[dict]:
    body = _get(
        f"{BASE}/invokeUraDS/v1",
        {"AccessKey": access_key, "Token": token},
        {"service": "PMI_Resi_Transaction", "batch": batch},
    )
    return body["Result"] or []


def fetch_all(access_key: str, progress=lambda batch: None) -> pd.DataFrame:
    token = get_token(access_key)
    projects: list[dict] = []
    for batch in (1, 2, 3, 4):
        progress(batch)
        projects.extend(fetch_batch(access_key, token, batch))
    return parse_projects(projects)


def _contract_date(mmyy: str) -> pd.Timestamp:
    mmyy = str(mmyy).zfill(4)
    return pd.Timestamp(year=2000 + int(mmyy[2:]), month=int(mmyy[:2]), day=1)


def parse_projects(projects: list[dict]) -> pd.DataFrame:
    """Flatten the API's project -> transactions nesting into transaction rows."""
    rows = []
    for proj in projects:
        x, y = proj.get("x"), proj.get("y")
        lat, lon = svy21_to_wgs84(float(x), float(y)) if x and y else (np.nan, np.nan)
        for t in proj.get("transaction", []):
            if int(t.get("noOfUnits") or 1) != 1:
                continue  # bulk deals report one total price for many units
            rows.append(
                {
                    "project": proj.get("project"),
                    "street": proj.get("street"),
                    "market_segment": proj.get("marketSegment"),
                    "district": str(t.get("district", "")).zfill(2),
                    "tenure": t.get("tenure"),
                    "property_type": t.get("propertyType"),
                    "type_of_sale": SALE_TYPES.get(str(t.get("typeOfSale")), t.get("typeOfSale")),
                    "floor_range": t.get("floorRange"),
                    "area_sqm": float(t["area"]),
                    "price": float(t["price"]),
                    "contract_date": _contract_date(t["contractDate"]),
                    "lat": lat,
                    "lon": lon,
                    "source": "ura",
                }
            )
    return pd.DataFrame(rows)


# Column names seen in URA's "Private Residential Property Transactions" CSV export,
# lower-cased with non-alphanumerics stripped, mapped to canonical names.
CSV_ALIASES = {
    "projectname": "project",
    "project": "project",
    "streetname": "street",
    "street": "street",
    "postaldistrict": "district",
    "district": "district",
    "marketsegment": "market_segment",
    "tenure": "tenure",
    "propertytype": "property_type",
    "type": "property_type",
    "typeofsale": "type_of_sale",
    "floorlevel": "floor_range",
    "floorrange": "floor_range",
    "transactedprice": "price",
    "price": "price",
    "areasqm": "area_sqm",
    "areasqft": "area_sqft",
    "saledate": "contract_date",
    "dateofsale": "contract_date",
    "contractdate": "contract_date",
    "noofunits": "units",
    "numberofunits": "units",
}


def _key(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def read_csv(path: str | Path) -> pd.DataFrame:
    raw = pd.read_csv(path)
    renamed = {}
    for col in raw.columns:
        key = _key(col)
        if key in CSV_ALIASES:
            renamed[col] = CSV_ALIASES[key]
        elif key.startswith("price") or key.startswith("transactedprice"):
            renamed[col] = "price"
        elif key.startswith("areasqm"):
            renamed[col] = "area_sqm"
        elif key.startswith("areasqft"):
            renamed[col] = "area_sqft"
    df = raw.rename(columns=renamed)
    df = df.loc[:, ~df.columns.duplicated()]
    for col in ("price", "area_sqm", "area_sqft"):
        if col in df:
            df[col] = pd.to_numeric(df[col].astype(str).str.replace(r"[,$\s]", "", regex=True), errors="coerce")
    if "area_sqm" not in df and "area_sqft" in df:
        df["area_sqm"] = df["area_sqft"] / 10.7639
    if "units" in df:
        df = df[pd.to_numeric(df["units"], errors="coerce").fillna(1) == 1]
    if "contract_date" in df:
        raw_dates = df["contract_date"].astype(str).str.strip()
        parsed = pd.to_datetime(raw_dates, format="%b-%y", errors="coerce")  # URA export: "Mar-24"
        fallback = pd.to_datetime(raw_dates[parsed.isna()], format="mixed", dayfirst=True, errors="coerce")
        df["contract_date"] = parsed.fillna(fallback)
    if "district" in df:
        df["district"] = df["district"].astype(str).str.extract(r"(\d+)")[0].str.zfill(2)
    df["source"] = "csv"
    return df
