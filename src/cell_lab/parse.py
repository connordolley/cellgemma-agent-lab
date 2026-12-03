"""Parse ``+GENE``/``-GENE`` model output into a ranked, signed gene list.

Strict on purpose: a malformed prediction fails loudly rather than scoring as a
weak result.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

TOKEN = re.compile(r"([+-])([A-Za-z0-9][A-Za-z0-9._-]*)")


class ParseError(ValueError):
    """The model output is not a readable ranked gene list."""


@dataclass(frozen=True)
class Prediction:
    """A parsed prediction.

    ``genes`` is in the order the model emitted them, which is the ranking by
    magnitude. ``signs`` holds +1 or -1 for each. ``dropped`` counts tokens that
    did not parse, and ``out_of_vocab`` the genes rejected against a supplied
    vocabulary; both are kept so a record can show how clean the output was.
    """

    genes: tuple[str, ...]
    signs: tuple[int, ...]
    dropped: int = 0
    out_of_vocab: tuple[str, ...] = ()
    #: Signed magnitudes, when the model gave them: log-fold-changes from a
    #: decoder, or numbers in a structured reply. Empty when the output was an
    #: order with no magnitudes, which is the CellGemma token case.
    weights: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        if len(self.signs) != len(self.genes):
            raise ParseError(
                f"{len(self.genes)} genes but {len(self.signs)} signs"
            )
        if self.weights and len(self.weights) != len(self.genes):
            raise ParseError(
                f"{len(self.genes)} genes but {len(self.weights)} weights"
            )

    def __len__(self) -> int:
        return len(self.genes)

    @property
    def up(self) -> tuple[str, ...]:
        return tuple(g for g, s in zip(self.genes, self.signs) if s > 0)

    @property
    def down(self) -> tuple[str, ...]:
        return tuple(g for g, s in zip(self.genes, self.signs) if s < 0)

    def signed_ranking(self) -> list[tuple[str, float]]:
        """Genes ordered most-up first to most-down last, with a signed weight.

        When the model gave magnitudes, those are used directly. When it gave
        only an order, position stands in for magnitude: the first gene emitted
        gets weight 1.0 and the last a weight near 0, carrying its own sign.
        Either way, sorting by the signed weight produces the ranking the
        enrichment score reads.
        """
        n = len(self.genes)
        if n == 0:
            return []
        if self.weights:
            weighted = list(zip(self.genes, self.weights))
        else:
            weighted = [
                (gene, sign * (n - i) / n)
                for i, (gene, sign) in enumerate(zip(self.genes, self.signs))
            ]
        weighted.sort(key=lambda pair: pair[1], reverse=True)
        return weighted


def parse_prediction(
    text: str,
    *,
    vocabulary: frozenset[str] | set[str] | None = None,
    min_genes: int = 1,
) -> Prediction:
    """Read ``+GENE``/``-GENE`` tokens out of the model's reply.

    Duplicates keep their first occurrence, since the first mention is the
    model's own highest-magnitude placement for that gene.
    """
    genes: list[str] = []
    signs: list[int] = []
    seen: set[str] = set()
    out_of_vocab: list[str] = []

    matches = list(TOKEN.finditer(text))
    consumed = sum(len(m.group(0)) for m in matches)
    leftover = len(re.sub(r"\s+", "", text)) - consumed

    for match in matches:
        sign, gene = match.group(1), match.group(2).upper()
        if gene in seen:
            continue
        if vocabulary is not None and gene not in vocabulary:
            out_of_vocab.append(gene)
            continue
        seen.add(gene)
        genes.append(gene)
        signs.append(1 if sign == "+" else -1)

    if len(genes) < min_genes:
        raise ParseError(
            f"found {len(genes)} usable gene token(s), expected at least "
            f"{min_genes}; the output is malformed or the vocabulary is wrong"
        )

    return Prediction(
        genes=tuple(genes),
        signs=tuple(signs),
        dropped=max(leftover, 0),
        out_of_vocab=tuple(out_of_vocab),
    )
