"""The transactions table: one row per caveated private residential sale.

Every source (URA API, URA CSV export, demo generator) parses into this shape;
everything downstream reads only these columns.
"""

from __future__ import annotations

import hashlib
import os
import re
from enum import StrEnum
from collections.abc import Callable
from io import BytesIO
from pathlib import Path

import pandas as pd

from .paths import data_dir

SQFT_PER_SQM = 10.7639

class Source(StrEnum):
    URA = "ura"  # Data Service API: authoritative, refreshed as a whole
    CSV = "csv"  # file exports: accumulate, one import per distinct file
    DEMO = "demo"  # synthetic, refreshed as a whole

    @property
    def replaces_on_save(self) -> bool:
        """Whether saving this source swaps out its earlier rows instead of adding to them."""
        return self is not Source.CSV


SEGMENTS = ("CCR", "RCR", "OCR")
REQUIRED = ("project", "area_sqm", "price", "contract_date")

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
    "source": "string",  # a Source value, stamped by save()
}

_FLOOR = re.compile(r"^\s*(B?\d+)\s*(?:to|-)\s*(B?\d+)\s*$", re.IGNORECASE)


def normalize_floor_range(value: object) -> object:
    """One format for every source: "06-10", "B1-B5". Unknown or missing becomes NA."""
    m = _FLOOR.match(str(value)) if pd.notna(value) else None
    if not m:
        return pd.NA
    return "-".join(p.upper() if p[0] in "bB" else p.zfill(2) for p in m.groups())


def normalize(df: pd.DataFrame) -> pd.DataFrame:
    """Coerce a source frame into the canonical columns and add derived ones."""
    missing = [c for c in REQUIRED if c not in df]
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
    out["floor_range"] = out.floor_range.map(normalize_floor_range).astype("string")
    out = out.dropna(subset=list(REQUIRED))
    out = out[(out.area_sqm > 0) & (out.price > 0)]
    out["area_sqft"] = out.area_sqm * SQFT_PER_SQM
    out["psf"] = out.price / out.area_sqft
    return out.reset_index(drop=True)


def store_path() -> Path:
    return data_dir() / "transactions.parquet"


def _read() -> pd.DataFrame:
    path = store_path()
    if not path.exists():
        return normalize(pd.DataFrame(columns=list(COLUMNS)))
    return pd.read_parquet(path)


def load() -> pd.DataFrame:
    """The store as the analysis should see it.

    URA API data is authoritative: CSV rows whose contract month falls inside the
    date range the API covers are hidden (they stay on disk, so removing the API
    data brings them back). Rows are never merged across sales, because two
    identical-looking sales in one month can be genuinely separate deals.
    """
    df = _read()
    ura_dates = df.contract_date[df.source == Source.URA]
    if ura_dates.empty:
        return df
    covered = (df.source == Source.CSV) & df.contract_date.between(ura_dates.min(), ura_dates.max())
    return df[~covered].reset_index(drop=True)


def save(df: pd.DataFrame, source: Source) -> pd.DataFrame:
    """Stamp rows with their source and add them to the local store.

    A source that replaces on save (URA, demo) swaps out its earlier rows, so a refresh
    never accumulates. CSV rows are appended, so callers importing files must guard
    against importing the same file twice (see import_once).
    """
    existing = _read()
    if source.replaces_on_save:
        existing = existing[existing.source != source]
    merged = pd.concat([existing, normalize(df.assign(source=source.value))], ignore_index=True)
    _write(merged)
    return merged


def import_once(data: bytes, parse: Callable[[BytesIO], pd.DataFrame]) -> int | None:
    """Parse and save a file unless these exact bytes were imported before.

    Returns rows imported, or None when the file was already imported.
    """
    marker = data_dir() / "imports" / hashlib.sha256(data).hexdigest()
    if marker.exists():
        return None
    df = parse(BytesIO(data))
    save(df, Source.CSV)
    marker.parent.mkdir(exist_ok=True)
    marker.touch()
    return len(df)


def remove_source(source: Source) -> pd.DataFrame:
    """Delete every row from one source and return what is left."""
    kept = _read()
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
