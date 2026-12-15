from types import SimpleNamespace

import numpy as np
import pytest

from condo.market import Growth
from condo.recommend import Label, Signal, _breakeven, _odds, _pricing, _return, recommend


@pytest.mark.parametrize(
    "gap, score",
    [(-0.20, 2), (-0.051, 2), (-0.049, 1), (0.0, 1), (0.01, 0), (0.049, 0), (0.051, -1), (0.099, -1), (0.101, -2)],
)
def test_pricing_scores_the_gap_to_comparable_median(gap, score):
    assert _pricing(1000 * (1 + gap), 1000.0, comps_n=5).score == score


def test_pricing_is_neutral_without_enough_comparables():
    assert _pricing(900, 1000.0, comps_n=2).score == 0
    assert _pricing(900, None, comps_n=0).score == 0


@pytest.mark.parametrize("margin, score", [(0.05, 2), (0.02, 2), (0.019, 1), (0.0, 1), (-0.001, -1), (-0.02, -1), (-0.021, -2)])
def test_breakeven_scores_history_minus_breakeven(margin, score):
    growth = Growth(mean=0.03 + margin, std=0.02, quarters=20, level="project")
    assert _breakeven(0.03, growth).score == score


def test_breakeven_is_neutral_without_history():
    assert _breakeven(0.03, None).score == 0


@pytest.mark.parametrize("p, score", [(0.9, 2), (0.75, 2), (0.74, 1), (0.6, 1), (0.59, 0), (0.45, 0), (0.44, -1), (0.3, -1), (0.29, -2)])
def test_odds_score_probability_of_profit(p, score):
    sim = SimpleNamespace(probability_of_profit=p, profits=np.zeros(5_000))
    signal = _odds(sim)
    assert signal.score == score
    assert "5,000" in signal.detail  # reports the real run count


@pytest.mark.parametrize("irr, score", [(0.12, 2), (0.08, 2), (0.07, 1), (0.04, 1), (0.03, 0), (0.02, 0), (0.01, -1), (0.0, -1), (-0.01, -2)])
def test_return_scores_irr(irr, score):
    outcome = SimpleNamespace(annualized_return=irr, cash_flows=(-1.0, 2.0))
    assert _return(outcome).score == score


def test_return_distinguishes_never_positive_from_uncomputable():
    never = _return(SimpleNamespace(annualized_return=float("nan"), cash_flows=(-5.0, -1.0)))
    assert never.score == -2 and "never turn positive" in never.detail
    odd = _return(SimpleNamespace(annualized_return=float("nan"), cash_flows=(-5.0, 9.0)))
    assert odd.score == 0 and "never" not in odd.detail


def verdict_for(monkeypatch, total):
    """Run recommend() with the four signals patched to sum to `total`."""
    import condo.recommend as r

    scores = iter([total, 0, 0, 0])
    monkeypatch.setattr(r, "_pricing", lambda *a: Signal("p", next(scores), ""))
    monkeypatch.setattr(r, "_breakeven", lambda *a: Signal("b", next(scores), ""))
    monkeypatch.setattr(r, "_odds", lambda *a: Signal("o", next(scores), ""))
    monkeypatch.setattr(r, "_return", lambda *a: Signal("r", next(scores), ""))
    return recommend(None, 0, None, None, 0, None, 0)


@pytest.mark.parametrize(
    "total, label",
    [(8, Label.FAVOURABLE), (3, Label.FAVOURABLE), (2, Label.MARGINAL), (-1, Label.MARGINAL), (-2, Label.UNFAVOURABLE), (-8, Label.UNFAVOURABLE)],
)
def test_verdict_label_follows_total(monkeypatch, total, label):
    v = verdict_for(monkeypatch, total)
    assert v.label == label and v.score == total
