"""EXPERIMENTAL. Score whether the perturbation pushes the transcriptome against the disease.

    R = -(ES(U) - ES(D)) / 2

where each ES is a weighted Kolmogorov-Smirnov statistic of that half of the
signature against the ranking. R runs -1 to 1 and positive means reversal.

Off by default, and opt-in only (``--experimental-scoring``, or
``evaluate(..., experimental_scoring=True)``). On real CellGemma output the
weight exponent and the ramp that turns emission order into magnitude can
flip the sign of R; see docs/scoring-sensitivity.md. So R never decides when
the loop stops, never sets the outcome and never appears in a claim. When
asked for, it is reported beside the result as a number to look at.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass
from typing import Iterable, Sequence

from .manifest import ScoringSpec
from .parse import Prediction


def enrichment_score(
    ranking: Sequence[tuple[str, float]],
    gene_set: Iterable[str],
    *,
    weight: float = 1.0,
) -> float:
    """Weighted KS enrichment of ``gene_set`` against a ranked list.

    ``ranking`` is (gene, signed weight) ordered most-up first. Returns the
    running-sum deviation of greatest magnitude, in [-1, 1]. A set with no hits
    in the ranking scores 0, which is the right answer: absent, not depleted.
    """
    members = {g.upper() for g in gene_set}
    if not members or not ranking:
        return 0.0

    hits = [(gene, value) for gene, value in ranking if gene.upper() in members]
    if not hits:
        return 0.0

    hit_mass = sum(abs(value) ** weight for _, value in hits)
    if hit_mass == 0.0:
        return 0.0

    miss_count = len(ranking) - len(hits)
    if miss_count == 0:
        return 0.0

    running = 0.0
    extreme = 0.0
    for gene, value in ranking:
        if gene.upper() in members:
            running += (abs(value) ** weight) / hit_mass
        else:
            running -= 1.0 / miss_count
        if abs(running) > abs(extreme):
            extreme = running
    return extreme


def reversal_score(
    prediction: Prediction,
    up: Iterable[str],
    down: Iterable[str],
    *,
    scoring: ScoringSpec | None = None,
) -> float:
    """R for one prediction against one disease signature.

    ``scoring`` carries every free parameter; the default is the manifest
    default, so a bare call and a default manifest agree.
    """
    scoring = scoring or ScoringSpec()
    ranking = prediction.signed_ranking(
        ramp=scoring.ramp, half_life=scoring.half_life
    )
    es_up = enrichment_score(ranking, up, weight=scoring.weight)
    es_down = enrichment_score(ranking, down, weight=scoring.weight)
    return -(es_up - es_down) / 2.0


@dataclass(frozen=True)
class Spread:
    """R across the runs of one screen, and the scoring block it was computed with.

    Descriptive only. Nothing reads it to make a decision.
    """

    n: int
    median: float
    iqr: float
    low: float
    high: float
    scoring: ScoringSpec = ScoringSpec()

    def to_dict(self) -> dict:
        return {
            "n": self.n,
            "median": self.median,
            "iqr": self.iqr,
            "low": self.low,
            "high": self.high,
            "scored_with": {
                "weight": self.scoring.weight,
                "ramp": self.scoring.ramp,
                "half_life": self.scoring.half_life,
            },
        }


def summarize(
    predictions: Sequence[Prediction],
    up: Iterable[str],
    down: Iterable[str],
    *,
    scoring: ScoringSpec | None = None,
) -> Spread:
    """R's median, interquartile range and extremes over a set of runs."""
    if not predictions:
        raise ValueError("summarize needs at least one prediction")

    scoring = scoring or ScoringSpec()
    up, down = list(up), list(down)
    scores = sorted(
        reversal_score(p, up, down, scoring=scoring) for p in predictions
    )
    median = statistics.median(scores)
    if len(scores) >= 4:
        quartiles = statistics.quantiles(scores, n=4, method="inclusive")
        q1, q3 = quartiles[0], quartiles[2]
    else:
        q1, q3 = scores[0], scores[-1]

    return Spread(
        n=len(scores),
        median=median,
        iqr=q3 - q1,
        low=scores[0],
        high=scores[-1],
        scoring=scoring,
    )
