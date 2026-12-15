"""Turn the numbers into a verdict with reasons.

Each rule scores one signal from -2 (bad) to +2 (good) against a list of cut points.
The verdict comes from the total.
"""

from __future__ import annotations

import math
from bisect import bisect_right
from dataclasses import dataclass
from enum import StrEnum

from .finance import Outcome
from .market import Growth, Simulation

# Cut points, ascending: a value at or above the nth cut scores one step higher.
PRICING_CUTS = (-0.10, -0.05, 0.0, 0.05)  # discount to comparable median psf (positive = cheaper)
BREAKEVEN_CUTS = (-0.02, 0.0, 0.02)  # historical growth minus breakeven growth
BREAKEVEN_SCORES = (-2, -1, 1, 2)  # no neutral score: you either clear breakeven or not
ODDS_CUTS = (0.30, 0.45, 0.60, 0.75)  # probability of profit
RETURN_CUTS = (0.0, 0.02, 0.04, 0.08)  # IRR
MIN_COMPARABLES = 3

SCORES = (-2, -1, 0, 1, 2)


class Label(StrEnum):
    UNFAVOURABLE = "Unfavourable"
    MARGINAL = "Marginal"
    FAVOURABLE = "Favourable"


LABEL_CUTS = (-1, 3)  # total below -1 is unfavourable, 3 or more is favourable


def _score(value: float, cuts: tuple[float, ...], scores: tuple[int, ...] = SCORES) -> int:
    return scores[bisect_right(cuts, value)]


@dataclass(frozen=True)
class Signal:
    name: str
    score: int
    detail: str


@dataclass(frozen=True)
class Verdict:
    label: Label
    score: int
    signals: tuple[Signal, ...]


def _pricing(listing_psf: float, comps_median_psf: float | None, comps_n: int) -> Signal:
    if comps_median_psf is None or comps_n < MIN_COMPARABLES:
        return Signal("Price vs recent sales", 0, f"Only {comps_n} comparable sales, so pricing can't be judged.")
    gap = listing_psf / comps_median_psf - 1
    side = "below" if gap < 0 else "above"
    return Signal(
        "Price vs recent sales",
        _score(-gap, PRICING_CUTS),
        f"Asking ${listing_psf:,.0f} psf is {abs(gap):.1%} {side} the median of {comps_n} comparable sales (${comps_median_psf:,.0f}).",
    )


def _breakeven(breakeven: float, growth: Growth | None) -> Signal:
    if growth is None:
        return Signal("Breakeven growth", 0, f"Needs {breakeven:.1%}/yr to break even. Not enough history to compare.")
    return Signal(
        "Breakeven growth",
        _score(growth.mean - breakeven, BREAKEVEN_CUTS, BREAKEVEN_SCORES),
        f"Needs {breakeven:.1%}/yr to break even; {growth.level} has averaged {growth.mean:.1%}/yr.",
    )


def _odds(sim: Simulation | None) -> Signal:
    if sim is None:
        return Signal("Chance of profit", 0, "No simulation without price history.")
    p = sim.probability_of_profit
    return Signal("Chance of profit", _score(p, ODDS_CUTS), f"{p:.0%} of {len(sim.profits):,} simulated price paths end in profit.")


def _return(outcome: Outcome) -> Signal:
    irr = outcome.annualized_return
    if math.isnan(irr):
        if max(outcome.cash_flows) <= 0:
            return Signal("Return on cash", -2, "Cash flows never turn positive.")
        return Signal("Return on cash", 0, "IRR could not be computed for these cash flows.")
    return Signal("Return on cash", _score(irr, RETURN_CUTS), f"Base case returns {irr:.1%}/yr on the cash you put in (IRR).")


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
    label = (Label.UNFAVOURABLE, Label.MARGINAL, Label.FAVOURABLE)[bisect_right(LABEL_CUTS, total)]
    return Verdict(label=label, score=total, signals=signals)
