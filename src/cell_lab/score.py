"""Score whether the perturbation pushes the transcriptome against the disease.

    R = -(ES(U) - ES(D)) / 2

where each ES is a weighted Kolmogorov-Smirnov statistic of that half of the
signature against the ranking. R runs -1 to 1 and positive means reversal. The
GPU supplies the ranking; everything here is arithmetic recomputed from it.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass
from typing import Iterable, Sequence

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
    weight: float = 1.0,
) -> float:
    """R for one prediction against one disease signature."""
    ranking = prediction.signed_ranking()
    es_up = enrichment_score(ranking, up, weight=weight)
    es_down = enrichment_score(ranking, down, weight=weight)
    return -(es_up - es_down) / 2.0


def jaccard(a: Iterable[str], b: Iterable[str]) -> float:
    sa, sb = {g.upper() for g in a}, {g.upper() for g in b}
    if not sa and not sb:
        return 1.0
    union = sa | sb
    return len(sa & sb) / len(union) if union else 0.0


def mean_pairwise_top_overlap(predictions: Sequence[Prediction], k: int = 100) -> float:
    """How much the runs agree on *which* genes moved, not just by how much.

    A tight score with a low gene overlap means the model is landing on the same
    number by different routes, which is a reason to distrust it.
    """
    if len(predictions) < 2:
        return 1.0
    tops = [p.genes[:k] for p in predictions]
    pairs = [
        jaccard(tops[i], tops[j])
        for i in range(len(tops))
        for j in range(i + 1, len(tops))
    ]
    return sum(pairs) / len(pairs)


STABLE_IQR_MAX = 0.15
STABLE_OVERLAP_MIN = 0.40


@dataclass(frozen=True)
class Spread:
    """What a set of runs of one manifest actually showed.

    Carries the thresholds it was judged by, so a result read later cannot be
    separated from the rule that called it stable.
    """

    n: int
    median: float
    iqr: float
    low: float
    high: float
    gene_overlap: float
    iqr_max: float = STABLE_IQR_MAX
    overlap_min: float = STABLE_OVERLAP_MIN

    @property
    def is_stable(self) -> bool:
        """Whether the model committed to an answer at all."""
        return self.iqr <= self.iqr_max and self.gene_overlap >= self.overlap_min


def summarize(
    predictions: Sequence[Prediction],
    up: Iterable[str],
    down: Iterable[str],
    *,
    top_k: int = 100,
    weight: float = 1.0,
    iqr_max: float = STABLE_IQR_MAX,
    overlap_min: float = STABLE_OVERLAP_MIN,
) -> Spread:
    """Reduce a set of runs to the three numbers the loop decides on."""
    if not predictions:
        raise ValueError("summarize needs at least one prediction")

    up, down = list(up), list(down)
    scores = sorted(
        reversal_score(p, up, down, weight=weight) for p in predictions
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
        gene_overlap=mean_pairwise_top_overlap(predictions, k=top_k),
        iqr_max=iqr_max,
        overlap_min=overlap_min,
    )


def separated_from(spread: Spread, control: Spread) -> bool:
    """Whether the result has cleared its own local control.

    Compares interquartile bands rather than medians, so a wide, uncommitted
    result cannot pass on the strength of its midpoint alone.
    """
    lower_edge = spread.median - spread.iqr / 2
    control_upper = control.median + control.iqr / 2
    return lower_edge > control_upper
