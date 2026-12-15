"""Location data: coordinate conversion, OneMap geocoding, OpenStreetMap amenities."""

from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import dataclass
from functools import cache

import pandas as pd
import requests

HEADERS = {"User-Agent": "condo-price-analysis/0.1"}
ONEMAP_SEARCH = "https://www.onemap.gov.sg/api/common/elastic/search"
NOMINATIM = "https://nominatim.openstreetmap.org/search"
OVERPASS_MIRRORS = (
    "https://overpass-api.de/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
)


@cache
def _svy21_transformer():
    from pyproj import Transformer

    return Transformer.from_crs("EPSG:3414", "EPSG:4326", always_xy=True)


def svy21_to_wgs84(x: float, y: float) -> tuple[float, float]:
    """URA x/y (SVY21 metres) to (lat, lon)."""
    lon, lat = _svy21_transformer().transform(x, y)
    return lat, lon


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6_371_000
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


@dataclass(frozen=True)
class Place:
    name: str
    address: str
    postal: str
    lat: float
    lon: float


def geocode(query: str, limit: int = 5) -> list[Place]:
    """Find a project, address or postal code. OneMap when ONEMAP_TOKEN is set, else Nominatim."""
    token = os.environ.get("ONEMAP_TOKEN")
    return _onemap(query, limit, token) if token else _nominatim(query, limit)


def _onemap(query: str, limit: int, token: str) -> list[Place]:
    resp = requests.get(
        ONEMAP_SEARCH,
        params={"searchVal": query, "returnGeom": "Y", "getAddrDetails": "Y", "pageNum": 1},
        headers={**HEADERS, "Authorization": token},
        timeout=20,
    )
    resp.raise_for_status()
    return [
        Place(
            name=r.get("BUILDING") or r.get("SEARCHVAL", ""),
            address=r.get("ADDRESS", ""),
            postal=r.get("POSTAL", ""),
            lat=float(r["LATITUDE"]),
            lon=float(r["LONGITUDE"]),
        )
        for r in resp.json().get("results", [])[:limit]
    ]


def _nominatim(query: str, limit: int) -> list[Place]:
    resp = requests.get(
        NOMINATIM,
        params={"q": query, "countrycodes": "sg", "format": "jsonv2", "addressdetails": 1, "limit": limit},
        headers=HEADERS,
        timeout=20,
    )
    resp.raise_for_status()
    return [
        Place(
            name=r.get("name") or r["display_name"].split(",")[0],
            address=r.get("display_name", ""),
            postal=r.get("address", {}).get("postcode", ""),
            lat=float(r["lat"]),
            lon=float(r["lon"]),
        )
        for r in resp.json()
    ]


@dataclass(frozen=True)
class Amenity:
    """One category. A place matches when every tag in `tags` has one of the listed values."""

    label: str
    tags: dict[str, tuple[str, ...]]

    def overpass_filter(self) -> str:
        return "".join(
            f'["{key}"="{values[0]}"]' if len(values) == 1 else f'["{key}"~"^({"|".join(values)})$"]'
            for key, values in self.tags.items()
        )

    def matches(self, tags: dict) -> bool:
        return all(tags.get(key) in values for key, values in self.tags.items())


# The single source for both the Overpass query and the tag matcher.
AMENITIES: tuple[Amenity, ...] = (
    Amenity("MRT/LRT station", {"railway": ("station",), "station": ("subway", "light_rail")}),
    Amenity("School", {"amenity": ("school",)}),
    Amenity("Supermarket", {"shop": ("supermarket",)}),
    Amenity("Mall", {"shop": ("mall",)}),
    Amenity("Hawker/food court", {"amenity": ("food_court", "marketplace")}),
    Amenity("Park", {"leisure": ("park",)}),
    Amenity("Clinic/hospital", {"amenity": ("clinic", "hospital", "doctors")}),
)


def _overpass_query(lat: float, lon: float, radius_m: int) -> str:
    parts = [f"nwr{a.overpass_filter()}(around:{radius_m},{lat},{lon});" for a in AMENITIES]
    return f"[out:json][timeout:60];({''.join(parts)});out center tags;"


def _category(tags: dict) -> str | None:
    return next((a.label for a in AMENITIES if a.matches(tags)), None)


def _relabel_primary_school(category: str | None, tags: dict) -> str | None:
    """Primary schools matter for Primary 1 registration, so they get their own label."""
    if category == "School" and "primary" in tags.get("name", "").lower():
        return "Primary school"
    return category


def _overpass(query: str) -> list[dict]:
    """Run a query on the first Overpass mirror that answers."""
    errors = []
    for url in OVERPASS_MIRRORS:
        try:
            resp = requests.post(url, data={"data": query}, headers=HEADERS, timeout=90)
            resp.raise_for_status()
            body = resp.json()
            # Overpass answers 200 with an empty element list and a remark when a query
            # times out or hits a runtime error; treat that as a failed mirror.
            remark = str(body.get("remark", "")).lower()
            if any(word in remark for word in ("error", "timed out", "timeout")):
                raise ValueError(f"Overpass remark: {body['remark']}")
            return body.get("elements", [])
        except (requests.RequestException, ValueError) as exc:
            errors.append(f"{url}: {exc}")
    raise RuntimeError("all Overpass mirrors failed:\n" + "\n".join(errors))


def nearby_amenities(lat: float, lon: float, radius_m: int = 1500) -> pd.DataFrame:
    """Amenities within radius_m of a point, nearest first. Cached on disk per point."""
    from .transactions import data_dir

    key = hashlib.sha1(f"{lat:.5f},{lon:.5f},{radius_m}".encode()).hexdigest()[:16]
    cache_file = data_dir() / "amenities" / f"{key}.json"
    if cache_file.exists():
        return pd.DataFrame(json.loads(cache_file.read_text()))

    rows = []
    for el in _overpass(_overpass_query(lat, lon, radius_m)):
        tags = el.get("tags", {})
        cat = _relabel_primary_school(_category(tags), tags)
        point = el.get("center") or el
        if cat is None or "lat" not in point:
            continue
        rows.append(
            {
                "category": cat,
                "name": tags.get("name", "(unnamed)"),
                "lat": point["lat"],
                "lon": point["lon"],
                "distance_m": round(haversine_m(lat, lon, point["lat"], point["lon"])),
            }
        )
    df = pd.DataFrame(rows, columns=["category", "name", "lat", "lon", "distance_m"])
    # Large stations and parks come back as several elements: keep the nearest per name.
    df = df.sort_values("distance_m").drop_duplicates(["category", "name"]).reset_index(drop=True)
    if not df.empty:  # an empty answer may be a quiet failure; ask again next time
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(df.to_json(orient="records"))
    return df


def amenity_summary(amenities: pd.DataFrame) -> pd.DataFrame:
    """Nearest distance and count within 1 km, per category."""
    if amenities.empty:
        return pd.DataFrame(columns=["category", "nearest", "nearest_m", "within_1km"])
    g = amenities.sort_values("distance_m").groupby("category")
    return pd.DataFrame(
        {
            "nearest": g["name"].first(),
            "nearest_m": g["distance_m"].first(),
            "within_1km": g["distance_m"].apply(lambda d: int((d <= 1000).sum())),
        }
    ).reset_index().sort_values("nearest_m")

