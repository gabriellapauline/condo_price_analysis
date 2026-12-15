"""Synthetic transactions so the app runs without a URA key. Not real data.

Project names are invented. The store tags every row source="demo" and the UI says so.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .transactions import SQFT_PER_SQM

# (name, district, segment, tenure, lat, lon, base psf in 2020)
DEMO_PROJECTS = [
    ("DEMO Orchard Vista", "09", "CCR", "Freehold", 1.3040, 103.8320, 2600),
    ("DEMO Tanglin Gardens", "10", "CCR", "Freehold", 1.3080, 103.8150, 2300),
    ("DEMO Novena Heights", "11", "RCR", "99 yrs from 2015", 1.3205, 103.8430, 1900),
    ("DEMO Queenstown Residences", "03", "RCR", "99 yrs from 2018", 1.2945, 103.8060, 1850),
    ("DEMO Tampines Grove", "18", "OCR", "99 yrs from 2016", 1.3540, 103.9440, 1350),
    ("DEMO Jurong Lakeside", "22", "OCR", "99 yrs from 2019", 1.3330, 103.7420, 1400),
    ("DEMO Punggol Waterway", "19", "OCR", "99 yrs from 2017", 1.4050, 103.9020, 1300),
    ("DEMO Bukit Timah Parc", "21", "OCR", "Freehold", 1.3400, 103.7760, 1700),
]


def generate(seed: int = 42, start: str = "2020-01-01", end: str = "2025-12-01") -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    months = pd.date_range(start, end, freq="MS")
    rows = []
    for name, district, segment, tenure, lat, lon, base in DEMO_PROJECTS:
        drift = rng.normal(0.035, 0.015)
        for i, month in enumerate(months):
            level = base * (1 + drift) ** (i / 12)
            for _ in range(rng.poisson(2)):
                area_sqm = float(rng.choice([50, 65, 80, 100, 120, 140])) + rng.normal(0, 3)
                psf = level * rng.normal(1, 0.06) * (1 + 0.004 * rng.integers(0, 10))
                floor = int(rng.integers(0, 8)) * 5 + 1
                rows.append(
                    {
                        "project": name,
                        "street": f"{name.removeprefix('DEMO ')} Road",
                        "district": district,
                        "market_segment": segment,
                        "tenure": tenure,
                        "property_type": "Condominium",
                        "type_of_sale": "Resale",
                        "floor_range": f"{floor:02d}-{floor + 4:02d}",
                        "area_sqm": round(area_sqm, 1),
                        "price": round(psf * area_sqm * SQFT_PER_SQM, -3),
                        "contract_date": month,
                        "lat": lat,
                        "lon": lon,
                    }
                )
    return pd.DataFrame(rows)
