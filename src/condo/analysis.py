"""One call from a listing and a financing plan to everything the UI shows."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from . import market
from .finance import Outcome, Purchase, breakeven_appreciation, evaluate, projected_price
from .market import Growth, Simulation
from .recommend import Verdict, recommend


@dataclass(frozen=True)
class Listing:
    project: str | None  # None when the unit is not in a known project
    price: float
    area_sqft: float

    @property
    def psf(self) -> float:
        return self.price / self.area_sqft


@dataclass(frozen=True)
class Analysis:
    outcome: Outcome  # base case at assumed_growth
    breakeven: float  # annual growth at which net profit is zero
    growth: Growth | None  # what history says, None without enough of it
    assumed_growth: float  # what the base case and simulation are centred on
    sim: Simulation
    comps: pd.DataFrame
    verdict: Verdict


def analyse(df: pd.DataFrame, listing: Listing, purchase: Purchase, *, growth_override: float | None = None) -> Analysis:
    """Evaluate buying `listing` on the terms in `purchase`.

    growth_override is a yearly rate (0.03 == 3%). Without it the base case uses the
    historical estimate, or DEFAULT_GROWTH when there is none. The simulation's
    spread comes from history, or DEFAULT_VOLATILITY.
    """
    growth = market.growth_estimate(df, listing.project) if len(df) else None
    if growth_override is not None:
        assumed = growth_override
    else:
        assumed = growth.mean if growth else market.DEFAULT_GROWTH
    outcome = evaluate(purchase, projected_price(purchase.price, assumed, purchase.months))
    breakeven = breakeven_appreciation(purchase)
    sim = market.simulate(purchase, assumed, growth.std if growth else market.DEFAULT_VOLATILITY)
    comps = market.comparables(df, listing.project, listing.area_sqft) if listing.project else df.iloc[0:0]
    comps_psf = float(comps.psf.median()) if len(comps) else None
    verdict = recommend(outcome, breakeven, growth, sim, listing.psf, comps_psf, len(comps))
    return Analysis(outcome, breakeven, growth, assumed, sim, comps, verdict)
