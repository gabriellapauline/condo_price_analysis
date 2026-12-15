"""Turn the numbers into a verdict with reasons.

Each rule scores one signal from -2 (bad) to +2 (good). The verdict comes from the total.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .finance import Outcome
from .market import Growth, Simulation


@dataclass(frozen=True)
class Signal:
    name: str
    score: int
    detail: str


@dataclass(frozen=True)
class Verdict:
    label: str  # Favourable / Marginal / Unfavourable
    score: int
    signals: tuple[Signal, ...]


def _pricing(listing_psf: float, comps_median_psf: float | None, comps_n: int) -> Signal:
    if comps_median_psf is None or comps_n < 3:
        return Signal("Price vs recent sales", 0, f"Only {comps_n} comparable sales, so pricing can't be judged.")
    gap = listing_psf / comps_median_psf - 1
    score = 2 if gap <= -0.05 else 1 if gap <= 0 else 0 if gap <= 0.05 else -1 if gap <= 0.10 else -2
    side = "below" if gap < 0 else "above"
    return Signal(
        "Price vs recent sales",
        score,
        f"Asking ${listing_psf:,.0f} psf is {abs(gap):.1%} {side} the median of {comps_n} comparable sales (${comps_median_psf:,.0f}).",
    )


def _breakeven(breakeven: float, growth: Growth | None) -> Signal:
    if growth is None:
        return Signal("Breakeven growth", 0, f"Needs {breakeven:.1%}/yr to break even. Not enough history to compare.")
    margin = growth.mean - breakeven
    score = 2 if margin >= 0.02 else 1 if margin >= 0 else -1 if margin >= -0.02 else -2
    return Signal(
        "Breakeven growth",
        score,
        f"Needs {breakeven:.1%}/yr to break even; {growth.level} has averaged {growth.mean:.1%}/yr.",
    )


def _odds(sim: Simulation | None) -> Signal:
    if sim is None:
        return Signal("Chance of profit", 0, "No simulation without price history.")
    p = sim.probability_of_profit
    score = 2 if p >= 0.75 else 1 if p >= 0.6 else 0 if p >= 0.45 else -1 if p >= 0.3 else -2
    return Signal("Chance of profit", score, f"{p:.0%} of 10,000 simulated price paths end in profit.")


def _return(outcome: Outcome) -> Signal:
    irr = outcome.annualized_return
    if math.isnan(irr):
        if max(outcome.cash_flows) <= 0:
            return Signal("Return on cash", -2, "Cash flows never turn positive.")
        return Signal("Return on cash", 0, "IRR could not be computed for these cash flows.")
    score = 2 if irr >= 0.08 else 1 if irr >= 0.04 else 0 if irr >= 0.02 else -1 if irr >= 0 else -2
    return Signal("Return on cash", score, f"Base case returns {irr:.1%}/yr on the cash you put in (IRR).")


def recommend(
    outcome: Outcome,
    breakeven: float,
    growth: Growth | None,
    sim: Simulation | None,
    listing_psf: float,
    comps_median_psf: float | None,
    comps_n: int,
) -> Verdict:
    signals = (
        _pricing(listing_psf, comps_median_psf, comps_n),
        _breakeven(breakeven, growth),
        _odds(sim),
        _return(outcome),
    )
    total = sum(s.score for s in signals)
    label = "Favourable" if total >= 3 else "Marginal" if total >= -1 else "Unfavourable"
    return Verdict(label=label, score=total, signals=signals)
