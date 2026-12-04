"""How much the runs agree, and on what: the quantity the loop decides on.

Agreement is the mean pairwise Jaccard overlap of the runs' top-k signed genes.
It reads only which genes the model put at the top and in which direction, so
it has no free scoring parameter: no weight exponent, no ramp, no signature.
That is the point. The reversal score's parameters can flip its sign (see
docs/scoring-sensitivity.md); nothing here can be tuned that way.

The consensus gene set G is the signed genes found in the top k of a strict
majority of runs. It is what a claim asserts the model predicted.
"""

from __future__ import annotations

import hashlib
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
    overlap_tolerance: float

    @property
    def settled(self) -> bool:
        """Whether J stopped moving between the last two blocks."""
        h = self.overlap_by_block
        return len(h) >= 2 and abs(h[-1] - h[-2]) <= self.overlap_tolerance

    @property
    def consistent(self) -> bool:
        return self.overlap >= self.overlap_min

    def to_dict(self) -> dict:
        return {
            "n": self.n,
            "overlap": self.overlap,
            "overlap_by_block": list(self.overlap_by_block),
            "settled": self.settled,
            "gene_set": self.gene_set.to_dict(),
            "judged_by": {
                "top_k": self.top_k,
                "overlap_min": self.overlap_min,
                "overlap_tolerance": self.overlap_tolerance,
            },
        }


def measure(
    predictions: Sequence[Prediction],
    *,
    top_k: int,
    overlap_min: float,
    overlap_tolerance: float,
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
        overlap_tolerance=overlap_tolerance,
    )
