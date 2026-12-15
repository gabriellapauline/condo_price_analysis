"""The transactions table: one row per caveated private residential sale.

Every source (URA API, URA CSV export, demo generator) parses into this shape;
everything downstream reads only these columns.
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

SQFT_PER_SQM = 10.7639

COLUMNS: dict[str, str] = {
    "project": "string",
    "street": "string",
    "district": "string",  # "01".."28"
    "market_segment": "string",  # CCR / RCR / OCR
    "tenure": "string",
    "property_type": "string",
    "type_of_sale": "string",  # New Sale / Sub Sale / Resale
    "floor_range": "string",
    "area_sqm": "float64",
    "price": "float64",
    "contract_date": "datetime64[ns]",  # first of the contract month
    "lat": "float64",
    "lon": "float64",
    "source": "string",  # ura / csv / demo
}

DEDUPE_KEY = ["project", "street", "area_sqm", "price", "contract_date", "floor_range"]


def normalize(df: pd.DataFrame) -> pd.DataFrame:
    """Coerce a source frame into the canonical columns and add derived ones."""
    missing = [c for c in ("project", "area_sqm", "price", "contract_date") if c not in df]
    if missing:
        raise ValueError(f"missing required columns: {missing}")
    out = pd.DataFrame(index=df.index)
    for col, dtype in COLUMNS.items():
        out[col] = df[col] if col in df else pd.NA
        if dtype == "datetime64[ns]":
            out[col] = pd.to_datetime(out[col], errors="coerce")
        elif dtype == "float64":
            out[col] = pd.to_numeric(out[col], errors="coerce").astype("float64")
        else:
            out[col] = out[col].astype("string")
    out = out.dropna(subset=["project", "area_sqm", "price", "contract_date"])
    out = out[(out.area_sqm > 0) & (out.price > 0)]
    out["area_sqft"] = out.area_sqm * SQFT_PER_SQM
    out["psf"] = out.price / out.area_sqft
    return out.reset_index(drop=True)


def data_dir() -> Path:
    path = Path(os.environ.get("CONDO_DATA_DIR", "data"))
    path.mkdir(parents=True, exist_ok=True)
    return path


def store_path() -> Path:
    return data_dir() / "transactions.parquet"


def load() -> pd.DataFrame:
    path = store_path()
    if not path.exists():
        return normalize(pd.DataFrame(columns=list(COLUMNS)))
    return pd.read_parquet(path)


def save(df: pd.DataFrame, *, replace_source: str | None = None) -> pd.DataFrame:
    """Merge rows into the local store. Rerunning with the same rows changes nothing.

    replace_source drops existing rows from that source first, so a refresh
    of the same feed replaces rather than accumulates.
    """
    existing = load()
    if replace_source is not None:
        existing = existing[existing.source != replace_source]
    merged = pd.concat([existing, normalize(df)], ignore_index=True)
    merged = merged.drop_duplicates(subset=DEDUPE_KEY + ["source"]).reset_index(drop=True)
    _write(merged)
    return merged


def remove_source(source: str) -> pd.DataFrame:
    """Delete every row from one source and return what is left."""
    kept = load()
    kept = kept[kept.source != source].reset_index(drop=True)
    _write(kept)
    return kept


def _write(df: pd.DataFrame) -> None:
    """Write via a temp file so a crash mid-write cannot corrupt the store."""
    path = store_path()
    tmp = path.with_name(path.name + ".tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def projects_with_location(df: pd.DataFrame) -> pd.DataFrame:
    """One row per project with its last known coordinates and a summary."""
    g = df.sort_values("contract_date").groupby("project", observed=True)
    summary = g.agg(
        district=("district", "last"),
        market_segment=("market_segment", "last"),
        tenure=("tenure", "last"),
        lat=("lat", "last"),
        lon=("lon", "last"),
        transactions=("price", "size"),
        median_psf=("psf", "median"),
        last_sale=("contract_date", "max"),
    )
    return summary.reset_index()
