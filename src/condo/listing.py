"""Pull listing details out of text copied from a property portal page.

PropertyGuru blocks automated fetches, so the user copies the listing page
(Cmd+A, Cmd+C) and pastes it. Parsing keys on patterns that every portal
prints (prices, sqft, "3 Beds", tenure) rather than one site's page layout.
"""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass, field

SQFT_PER_SQM = 10.7639

_MONEY = re.compile(r"(?:S\$|\$)\s*(\d[\d,]*(?:\.\d+)?)\s*([mMkK](?![a-zA-Z]))?")
_NOT_PRICE_AFTER = re.compile(r"^\s*(?:psf|/\s*(?:sq\s?ft|sqft|psf|mo|month)|per\s+(?:sq|month)|monthly)", re.I)
_AREA = re.compile(r"(\d[\d,]*(?:\.\d+)?)\s*(sq\.?\s?ft|sqft|sf|sq\.?\s?m|sqm)\b", re.I)
_BEDS = re.compile(r"\b(\d{1,2})\s*(?:\+\s*\d\s*)?(?:beds?|bedrooms?|br)\b", re.I)
_BATHS = re.compile(r"\b(\d{1,2})\s*(?:baths?|bathrooms?)\b", re.I)
_TENURE = re.compile(r"\b(freehold|999[- ]?(?:year|yr)s?(?:\s+leasehold)?|99[- ]?(?:year|yr)s?(?:\s+leasehold)?|leasehold)\b", re.I)
_BUILT = re.compile(r"\b(?:built|top|completed|completion)\D{0,20}((?:19|20)\d{2})\b", re.I)
_DISTRICT_WORD = re.compile(r"\bDistrict\s+(\d{1,2})\b", re.I)
_DISTRICT_CODE = re.compile(r"\bD\s?(\d{1,2})\b")  # also appears in portal footers, so tried last
_RENT = re.compile(
    r"(?:tenanted|rented|rental|tenancy)[^$\n]{0,40}\$\s*(\d[\d,]*)\s*(?:/\s*(?:mo|month)|per\s+month|pm)\b", re.I
)
_POSTAL = re.compile(r"\bSingapore\s*(\d{6})\b", re.I)
_URL = re.compile(r"propertyguru\.com\.sg/listing/(?:for-sale-)?([a-z0-9-]+?)-(\d{6,})", re.I)


@dataclass(frozen=True)
class ListingDetails:
    price: float | None = None
    area_sqft: float | None = None
    bedrooms: int | None = None
    bathrooms: int | None = None
    tenure: str | None = None
    built_year: int | None = None
    district: str | None = None
    postal: str | None = None
    project: str | None = None  # a name from the known projects, when one matched
    url_hint: str | None = None  # project words taken from a pasted listing URL
    monthly_rent: float | None = None  # current tenancy, when the listing states one
    missing: tuple[str, ...] = field(default=())

    @property
    def psf(self) -> float | None:
        return self.price / self.area_sqft if self.price and self.area_sqft else None


def _number(raw: str) -> float:
    return float(raw.replace(",", ""))


def _price(text: str) -> float | None:
    """The first sale-sized amount that isn't a psf figure or a monthly payment."""
    for m in _MONEY.finditer(text):
        if _NOT_PRICE_AFTER.match(text[m.end():]):
            continue
        value = _number(m.group(1))
        suffix = (m.group(2) or "").lower()
        value *= 1_000_000 if suffix == "m" else 1_000 if suffix == "k" else 1
        if value >= 100_000:
            return value
    return None


def _area(text: str) -> float | None:
    for m in _AREA.finditer(text):
        before = text[max(0, m.start() - 3):m.start()]
        if "$" in before:
            continue  # "$1,750 psf"-style figures
        value = _number(m.group(1))
        sqft = value if "f" in m.group(2).lower() else value * SQFT_PER_SQM
        if 150 <= sqft <= 20_000:
            return round(sqft)
    return None


def _first_int(pattern: re.Pattern, text: str) -> int | None:
    m = pattern.search(text)
    return int(m.group(1)) if m else None


def _tenure(text: str) -> str | None:
    m = _TENURE.search(text)
    if not m:
        return None
    raw = m.group(1).lower()
    if raw == "freehold":
        return "Freehold"
    if raw.startswith("999"):
        return "999-year leasehold"
    if raw.startswith("99"):
        return "99-year leasehold"
    return "Leasehold"


def _district(text: str) -> str | None:
    for pattern in (_DISTRICT_WORD, _DISTRICT_CODE):
        for m in pattern.finditer(text):
            if 1 <= int(m.group(1)) <= 28:
                return f"{int(m.group(1)):02d}"
    return None


def _key(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def match_project(text: str, known_projects: list[str], hint: str | None = None) -> str | None:
    """The known project whose name appears in the text; else the closest to the URL hint or title."""
    if not known_projects:
        return None
    haystack = _key(text + " " + (hint or ""))
    keyed = {_key(p): p for p in known_projects if len(_key(p)) >= 4}
    # Portal pages also name nearby and same-developer projects, so the listing's own
    # project is the one named most often. Ties go to the longer name ("Marina One
    # Residences" over "Marina One").
    counts = {k: haystack.count(k) for k in keyed if k in haystack}
    if counts:
        return keyed[max(counts, key=lambda k: (counts[k], len(k)))]
    candidates = [hint] if hint else []
    candidates += [line for line in text.splitlines() if line.strip()][:5]
    for cand in candidates:
        close = difflib.get_close_matches(_key(cand), list(keyed), n=1, cutoff=0.8)
        if close:
            return keyed[close[0]]
    return None


def parse_listing(text: str, known_projects: list[str] | None = None) -> ListingDetails:
    url = _URL.search(text)
    hint = url.group(1).replace("-", " ") if url else None
    details = {
        "price": _price(text),
        "area_sqft": _area(text),
        "bedrooms": _first_int(_BEDS, text),
        "bathrooms": _first_int(_BATHS, text),
        "tenure": _tenure(text),
        "built_year": _first_int(_BUILT, text),
        "district": _district(text),
        "monthly_rent": _number(m.group(1)) if (m := _RENT.search(text)) else None,
        "postal": m.group(1) if (m := _POSTAL.search(text)) else None,
        "project": match_project(text, known_projects or [], hint),
        "url_hint": hint,
    }
    missing = tuple(k for k in ("price", "area_sqft", "project") if details[k] is None)
    return ListingDetails(**details, missing=missing)
