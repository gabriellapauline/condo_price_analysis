"""Market statistics from the transactions table: comparables, growth, simulation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .finance import Purchase, profit_for_sale_prices

MIN_QUARTERS = 8  # history needed before trusting a growth estimate


def psf_by_quarter(df: pd.DataFrame) -> pd.Series:
    """Median psf per calendar quarter."""
    if df.empty:
        return pd.Series(dtype=float)
    q = df.contract_date.dt.to_period("Q")
    return df.groupby(q).psf.median().sort_index()


def comparables(
    df: pd.DataFrame, project: str, area_sqft: float, *, months: int = 24, size_tolerance: float = 0.25
) -> pd.DataFrame:
    """Same-project sales of similar size in the recent window."""
    if df.empty:
        return df
    cutoff = df.contract_date.max() - pd.DateOffset(months=months)
    lo, hi = area_sqft * (1 - size_tolerance), area_sqft * (1 + size_tolerance)
    mask = (df.project == project) & (df.contract_date >= cutoff) & df.area_sqft.between(lo, hi)
    return df[mask].sort_values("contract_date")


@dataclass(frozen=True)
class Growth:
    mean: float  # mean year-on-year change in median psf
    std: float
    quarters: int
    level: str  # which slice the estimate came from: project / district / segment / market


def growth_estimate(df: pd.DataFrame, project: str | None = None) -> Growth | None:
    """Year-on-year psf growth, from the narrowest slice with enough history."""
    row = df[df.project == project].iloc[-1] if project and (df.project == project).any() else None
    slices: list[tuple[str, pd.DataFrame]] = []
    if row is not None:
        slices.append(("project", df[df.project == project]))
        if pd.notna(row.district):
            slices.append((f"district {row.district}", df[df.district == row.district]))
        if pd.notna(row.market_segment):
            slices.append((str(row.market_segment), df[df.market_segment == row.market_segment]))
    slices.append(("whole market", df))

    for level, part in slices:
        series = psf_by_quarter(part)
        if len(series) < MIN_QUARTERS:
            continue
        full = series.reindex(pd.period_range(series.index.min(), series.index.max(), freq="Q"))
        yoy = (full / full.shift(4) - 1).dropna()
        if len(yoy) < 4:
            continue
        return Growth(mean=float(yoy.mean()), std=float(yoy.std(ddof=1)), quarters=len(series), level=level)
    return None


@dataclass(frozen=True)
class Simulation:
    profits: np.ndarray
    sale_prices: np.ndarray

    @property
    def probability_of_profit(self) -> float:
        return float((self.profits > 0).mean())

    def percentile(self, q: float) -> float:
        return float(np.percentile(self.profits, q))


def simulate(p: Purchase, growth: Growth, *, runs: int = 10_000, seed: int = 7) -> Simulation:
    """Monte Carlo of sale prices with yearly returns drawn from the historical distribution."""
    rng = np.random.default_rng(seed)
    whole, frac = divmod(p.months, 12)
    years = whole + (1 if frac else 0)
    returns = rng.normal(growth.mean, growth.std, size=(runs, years))
    returns = np.clip(returns, -0.9, None)
    if frac:
        returns[:, -1] = (1 + returns[:, -1]) ** (frac / 12) - 1
    sale_prices = p.price * np.prod(1 + returns, axis=1)
    return Simulation(profits=profit_for_sale_prices(p, sale_prices), sale_prices=sale_prices)
