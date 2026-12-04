"""How much the runs agree, and on what: the quantity the loop decides on.

Agreement is J, the mean pairwise Jaccard overlap of the runs' top-k signed
genes. It reads only which genes the model put at the top and in which
direction, so it carries no scoring parameter: no weight exponent, no ramp, no
signature. The reversal score's parameters can flip its sign (see
docs/scoring-sensitivity.md); nothing here can be tuned that way.

J does have one free parameter of its own, ``top_k``, and it is not harmless:
J rises with k, reaching 1.0 when k covers the whole emitted list however
badly the ranking is shuffled, because then every run holds the same gene set.
So ``top_k`` and ``overlap_min`` are a coupled pair and a threshold means
nothing without its k; see docs/overlap-sensitivity.md.

The consensus gene set G is the signed genes found in the top k of a strict
majority of runs. It is what a claim asserts the model predicted.

Precision, not a delta, decides when to stop. J is a mean over n(n-1)/2
pairs, so its change between consecutive blocks shrinks as n grows whatever
the model does, and a rule reading that change would eventually fire even for
a maximally inconsistent model. ``half_width`` is instead a jackknife 95%
confidence half-width for J, so stopping is a statement about how precisely J
is known.
"""

from __future__ import annotations

import hashlib
import statistics
from dataclasses import dataclass
from typing import Iterable, Sequence

from .parse import Prediction


def jaccard(a: Iterable[str], b: Iterable[str]) -> float:
    sa, sb = {g.upper() for g in a}, {g.upper() for g in b}
    if not sa and not sb:
        return 1.0
    union = sa | sb
    return len(sa & sb) / len(union) if union else 0.0


def signed_top(prediction: Prediction, k: int) -> list[str]:
    """The first ``k`` genes as ``+GENE`` / ``-GENE``, in emission order.

    Signed, because a gene called up in one run and down in the next is a
    disagreement, not an agreement.
    """
    return [
        f"{'+' if s > 0 else '-'}{g}"
        for g, s in zip(prediction.genes[:k], prediction.signs[:k])
    ]


def mean_pairwise_overlap(predictions: Sequence[Prediction], k: int = 100) -> float:
    """Mean Jaccard overlap of the runs' signed top-k genes, over every pair.

    1.0 for fewer than two runs, which is why the loop never reads it until it
    has two.
    """
    if len(predictions) < 2:
        return 1.0
    tops = [signed_top(p, k) for p in predictions]
    pairs = [
        jaccard(tops[i], tops[j])
        for i in range(len(tops))
        for j in range(i + 1, len(tops))
    ]
    return sum(pairs) / len(pairs)


#: Kept for callers of the old name. Now signed.
mean_pairwise_top_overlap = mean_pairwise_overlap


def cross_overlap(
    a: Sequence[Prediction], b: Sequence[Prediction], k: int = 100
) -> float:
    """Mean Jaccard overlap of every run of one arm against every run of another.

    The number that says whether the model is responding to the input or
    reproducing the prompt. Compared with each arm's own J: if two arms that
    differ in the perturbation overlap each other about as much as they
    overlap themselves, J is measuring prompt stability, not a response to the
    perturbation.
    """
    if not a or not b:
        return 0.0
    tops_a = [signed_top(p, k) for p in a]
    tops_b = [signed_top(p, k) for p in b]
    pairs = [jaccard(x, y) for x in tops_a for y in tops_b]
    return sum(pairs) / len(pairs)


def jackknife_half_width(predictions: Sequence[Prediction], k: int = 100) -> float | None:
    """A 95% confidence half-width for J, by leave-one-run-out jackknife.

    Deterministic, so it needs no seed and adds no hashed parameter, and
    unbiased for a pairwise mean. A bootstrap over runs was measured and
    rejected: resampling with replacement duplicates runs, and a run paired
    with its own copy scores 1.0, which biases J upward by as much as 0.09 on
    noisy runs (see docs/overlap-sensitivity.md).

    None when there are fewer than three runs, where the estimate has no
    spread to read.
    """
    n = len(predictions)
    if n < 3:
        return None
    loo = [
        mean_pairwise_overlap(
            [p for j, p in enumerate(predictions) if j != i], k=k
        )
        for i in range(n)
    ]
    mean = statistics.fmean(loo)
    variance = (n - 1) / n * sum((value - mean) ** 2 for value in loo)
    return 1.96 * variance**0.5


@dataclass(frozen=True)
class GeneSet:
    """The signed genes a strict majority of runs placed in their top k.

    Ordered by mean position among the runs that placed them, so the first
    gene listed is the one the model put highest on average.
    """

    up: tuple[str, ...] = ()
    down: tuple[str, ...] = ()

    def __len__(self) -> int:
        return len(self.up) + len(self.down)

    def sha256(self) -> str:
        """Identity of the set, independent of order, for a graph node id."""
        tokens = sorted([f"+{g}" for g in self.up] + [f"-{g}" for g in self.down])
        return hashlib.sha256(" ".join(tokens).encode("utf-8")).hexdigest()

    @property
    def id(self) -> str:
        return f"GENESET:{self.sha256()[:16]}"

    def to_dict(self) -> dict:
        return {"id": self.id, "sha256": self.sha256(), "up": list(self.up), "down": list(self.down)}


def consensus(predictions: Sequence[Prediction], k: int = 100) -> GeneSet:
    """G: signed genes in the top k of more than half the runs."""
    if not predictions:
        return GeneSet()
    counts: dict[str, int] = {}
    positions: dict[str, int] = {}
    for p in predictions:
        for i, token in enumerate(signed_top(p, k)):
            counts[token] = counts.get(token, 0) + 1
            positions[token] = positions.get(token, 0) + i
    need = len(predictions) // 2 + 1
    kept = sorted(
        (t for t, c in counts.items() if c >= need),
        key=lambda t: (positions[t] / counts[t], t),
    )
    return GeneSet(
        up=tuple(t[1:] for t in kept if t[0] == "+"),
        down=tuple(t[1:] for t in kept if t[0] == "-"),
    )


@dataclass(frozen=True)
class Agreement:
    """What the runs of one screen agreed on, and the rule that judged it.

    ``overlap_by_block`` is J after each block that added a usable run, so a
    reader can see the stopping rule fire rather than take it on trust.
    """

    n: int
    overlap: float
    overlap_by_block: tuple[float, ...]
    gene_set: GeneSet
    top_k: int
    overlap_min: float
    overlap_precision: float
    #: Jackknife 95% confidence half-width for J. None below three runs.
    half_width: float | None = None

    @property
    def settled(self) -> bool:
        """Whether J is known to the precision the manifest asked for."""
        return self.half_width is not None and self.half_width <= self.overlap_precision

    @property
    def consistent(self) -> bool:
        return self.overlap >= self.overlap_min

    @property
    def interval(self) -> tuple[float, float] | None:
        """J's confidence interval, clipped to [0, 1]."""
        if self.half_width is None:
            return None
        return (
            max(0.0, self.overlap - self.half_width),
            min(1.0, self.overlap + self.half_width),
        )

    @property
    def consistent_is_certain(self) -> bool:
        """Whether the whole interval sits on one side of ``overlap_min``.

        False means J's interval straddles the threshold, so consistent or
        inconsistent is the verdict for a number that is not resolved well
        enough to support it.
        """
        interval = self.interval
        if interval is None:
            return False
        low, high = interval
        return low >= self.overlap_min or high < self.overlap_min

    def to_dict(self) -> dict:
        interval = self.interval
        return {
            "n": self.n,
            "overlap": self.overlap,
            "overlap_by_block": list(self.overlap_by_block),
            "half_width": self.half_width,
            "interval": None if interval is None else list(interval),
            "settled": self.settled,
            "straddles_overlap_min": not self.consistent_is_certain,
            "gene_set": self.gene_set.to_dict(),
            "judged_by": {
                "top_k": self.top_k,
                "overlap_min": self.overlap_min,
                "overlap_precision": self.overlap_precision,
            },
        }


def measure(
    predictions: Sequence[Prediction],
    *,
    top_k: int,
    overlap_min: float,
    overlap_precision: float,
    history: Sequence[float] = (),
) -> Agreement:
    """Reduce a set of runs to their agreement, appending to ``history``."""
    j = mean_pairwise_overlap(predictions, k=top_k)
    return Agreement(
        n=len(predictions),
        overlap=j,
        overlap_by_block=(*history, j),
        gene_set=consensus(predictions, k=top_k),
        top_k=top_k,
        overlap_min=overlap_min,
        overlap_precision=overlap_precision,
        half_width=jackknife_half_width(predictions, k=top_k),
    )


def contains(gene_set: GeneSet, token: str) -> bool:
    """Whether a signed token such as ``+IL6`` is in the consensus set."""
    sign, gene = token[0], token[1:].upper()
    return gene in {g.upper() for g in (gene_set.up if sign == "+" else gene_set.down)}
