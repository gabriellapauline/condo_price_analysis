"""Market statistics from the transactions table: comparables, growth, simulation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .finance import Purchase, profit_for_sale_prices

MIN_YOY_POINTS = 4  # year-on-year observations needed before trusting a growth estimate
MIN_WINDOW_SALES = 5  # a trailing year with fewer sales than this has no usable median
TRAILING_QUARTERS = 4
DEFAULT_VOLATILITY = 0.05  # yearly std of growth assumed when there is no history to measure
DEFAULT_GROWTH = 0.02  # yearly growth assumed when there is no history and the user gave none


def trailing_year_psf(df: pd.DataFrame) -> pd.Series:
    """Median psf over the four quarters ending at each quarter, pooling the raw sales.

    Pooling sales rather than averaging quarterly medians keeps a quarter with two
    sales from counting as much as one with fifty. Windows with too few sales are NaN.
    """
    if df.empty:
        return pd.Series(dtype=float)
    q = df.contract_date.dt.to_period("Q")
    quarters = pd.period_range(q.min(), q.max(), freq="Q")
    ordinal = q.map(lambda x: x.ordinal).to_numpy()
    psf = df.psf.to_numpy()
    out = {}
    for end in quarters:
        in_window = (ordinal > end.ordinal - TRAILING_QUARTERS) & (ordinal <= end.ordinal)
        out[end] = float(np.median(psf[in_window])) if in_window.sum() >= MIN_WINDOW_SALES else np.nan
    return pd.Series(out)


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
    mean: float  # mean year-on-year change in trailing-year median psf
    std: float
    quarters: int  # quarters of history the estimate spans
    level: str  # which slice the estimate came from: project / district / segment / market


def _growth_of(part: pd.DataFrame, level: str) -> Growth | None:
    series = trailing_year_psf(part)
    yoy = (series / series.shift(TRAILING_QUARTERS) - 1).dropna()
    if len(yoy) < MIN_YOY_POINTS:
        return None
    return Growth(mean=float(yoy.mean()), std=float(yoy.std(ddof=1)), quarters=len(series), level=level)


def growth_estimate(df: pd.DataFrame, project: str | None = None) -> Growth | None:
    """Year-on-year psf growth, from the narrowest slice with enough history.

    Slices go project, district, market segment, whole market, all restricted to the
    project's property type so a condo is not judged by landed or executive-condo sales.
    """
    sales = df[df.project == project] if project else df.iloc[0:0]
    slices: list[tuple[str, pd.DataFrame]] = []
    if not sales.empty:
        latest = sales.sort_values("contract_date").iloc[-1]
        like = df[df.property_type == latest.property_type] if pd.notna(latest.property_type) else df
        slices.append(("project", like[like.project == project]))
        if pd.notna(latest.district):
            slices.append((f"district {latest.district}", like[like.district == latest.district]))
        if pd.notna(latest.market_segment):
            slices.append((str(latest.market_segment), like[like.market_segment == latest.market_segment]))
        slices.append(("whole market", like))
    else:
        slices.append(("whole market", df))

    for level, part in slices:
        growth = _growth_of(part, level)
        if growth:
            return growth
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


def simulate(p: Purchase, mean: float, std: float, *, runs: int = 10_000, seed: int = 7) -> Simulation:
    """Monte Carlo of sale prices with yearly returns drawn from Normal(mean, std)."""
    rng = np.random.default_rng(seed)
    whole, frac = divmod(p.months, 12)
    years = whole + (1 if frac else 0)
    returns = rng.normal(mean, std, size=(runs, years))
    returns = np.clip(returns, -0.9, None)
    if frac:
        returns[:, -1] = (1 + returns[:, -1]) ** (frac / 12) - 1
    sale_prices = p.price * np.prod(1 + returns, axis=1)
    return Simulation(profits=profit_for_sale_prices(p, sale_prices), sale_prices=sale_prices)
