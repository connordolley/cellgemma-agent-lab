"""A JSON dialect, for a server that returns per-gene numbers instead of tokens.

Accepts ``{"up": [...], "down": [...]}``, ``{"genes": {"AAA": 1.8}}`` or
``{"genes": [{"gene": "AAA", "lfc": 1.8}]}``. No preamble needed. It also keeps
the dialect seam honest by being a genuinely different format.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from ..manifest import Manifest
from ..parse import ParseError, Prediction


@dataclass(frozen=True)
class SignedJSONDialect:
    """JSON in, signed per-gene JSON out."""

    id: str = "signed-json/1"
    description: str = (
        "A structured alternative to a trained prose template: JSON request, "
        "JSON reply with ordered gene lists or signed log-fold-changes."
    )
    requires_preamble: bool = False
    stop_tokens: tuple[str, ...] = ()
    add_special_tokens: bool = True
    #: Cap on the baseline genes sent. 0 means all of them.
    max_source_genes: int = 0

    def render(self, manifest: Manifest, *, wrap: bool = True) -> str:
        p = manifest.perturbation
        ctx = manifest.cell_context
        source = ctx.source_genes
        if self.max_source_genes:
            source = source[: self.max_source_genes]
        payload: dict[str, Any] = {
            "task": "perturbation_response",
            "perturbation": {
                "kind": p.kind,
                "description": p.description,
                "smiles": p.smiles,
                "genes": list(p.genes),
            },
            "cell_context": {
                "name": ctx.name,
                "expressed_genes": list(source),
                "mean_shift_genes": list(ctx.mean_shift_genes),
            },
            "return": "signed_log_fold_changes",
        }
        if manifest.preamble.strip():
            payload["instructions"] = manifest.preamble.strip()
        return json.dumps(payload, sort_keys=True, separators=(",", ":"))

    def parse(
        self,
        text: str,
        *,
        vocabulary: frozenset[str] | set[str] | None = None,
        min_genes: int = 1,
    ) -> Prediction:
        try:
            body = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ParseError(f"reply is not JSON: {exc}") from exc
        if not isinstance(body, dict):
            raise ParseError(f"expected a JSON object, got {type(body).__name__}")

        pairs: list[tuple[str, float | None]] = []
        if "genes" in body:
            genes = body["genes"]
            if isinstance(genes, dict):
                pairs = [(str(g), float(v)) for g, v in genes.items()]
            elif isinstance(genes, list):
                for item in genes:
                    if not isinstance(item, dict):
                        raise ParseError("each entry of 'genes' must be an object")
                    name = item.get("gene") or item.get("name")
                    value = item.get("lfc", item.get("value"))
                    if name is None or value is None:
                        raise ParseError(
                            "each entry of 'genes' needs a gene name and a value"
                        )
                    pairs.append((str(name), float(value)))
            else:
                raise ParseError("'genes' must be an object or a list")
            pairs.sort(key=lambda pair: -abs(pair[1] or 0.0))
        elif "up" in body or "down" in body:
            for name in body.get("up", ()) or ():
                pairs.append((str(name), None))
            for name in body.get("down", ()) or ():
                pairs.append((str(name), None))
            if not isinstance(body.get("up", []), list) or not isinstance(
                body.get("down", []), list
            ):
                raise ParseError("'up' and 'down' must be lists")
        else:
            raise ParseError(
                "reply has neither 'genes' nor 'up'/'down'; nothing to rank"
            )

        signed = "genes" in body
        up_set = {str(g).upper() for g in (body.get("up") or ())}

        names: list[str] = []
        signs: list[int] = []
        weights: list[float] = []
        seen: set[str] = set()
        out_of_vocab: list[str] = []

        for name, value in pairs:
            gene = name.upper()
            if gene in seen:
                continue
            if vocabulary is not None and gene not in vocabulary:
                out_of_vocab.append(gene)
                continue
            seen.add(gene)
            names.append(gene)
            if signed:
                assert value is not None
                signs.append(1 if value >= 0 else -1)
                weights.append(float(value))
            else:
                signs.append(1 if gene in up_set else -1)

        if len(names) < min_genes:
            raise ParseError(
                f"found {len(names)} usable gene(s), expected at least {min_genes}"
            )

        return Prediction(
            genes=tuple(names),
            signs=tuple(signs),
            out_of_vocab=tuple(out_of_vocab),
            weights=tuple(weights) if signed else (),
        )

    def spec(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "input": "JSON object, task=perturbation_response",
            "output": "JSON: {'genes': {...}} or {'up': [...], 'down': [...]}",
            "max_source_genes": self.max_source_genes,
            "requires_preamble": self.requires_preamble,
            "add_special_tokens": self.add_special_tokens,
        }


__all__ = ["SignedJSONDialect"]
