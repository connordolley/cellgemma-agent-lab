"""Turn a result into typed claims a knowledge graph can ingest.

Every evaluated manifest emits exactly one claim, whatever its outcome. The
claim asserts only what happened:

    model M, revision R, predicts gene set G for perturbation P in context C,
    with run-to-run overlap J, under manifest hash H.

It carries no reversal score, no disease and no confidence grade. R is
experimental and its sign depends on scoring parameters
(docs/scoring-sensitivity.md); a disease enters only through R; and a grade
would be an opinion layered on top of J, which is already the measurement.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from .manifest import Manifest

if TYPE_CHECKING:  # pragma: no cover
    from .service import Result

SCHEMA = "cellgemma-agent-lab/claim/2"

#: What the predicates mean, kept here so a consumer can resolve them.
PREDICATES = {
    "predicted_gene_set_in_context": (
        "Sampled repeatedly from one pinned manifest, the model placed this "
        "signed gene set in its top k in a majority of runs, for this "
        "perturbation in this cell context. A statement about model output, "
        "not an observation, and not evidence of any effect on disease."
    ),
}


@dataclass(frozen=True)
class Claim:
    """One typed edge: perturbation -> predicted gene set, with its evidence."""

    subject: str
    predicate: str
    object: str
    model: str
    model_revision: str
    context: str
    gene_set: dict[str, Any]
    overlap: float | None
    n: int
    outcome: str
    manifest_sha256: str
    evidence: dict[str, Any]
    subject_label: str = ""
    caveats: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA,
            "subject": self.subject,
            "subject_label": self.subject_label,
            "predicate": self.predicate,
            "predicate_means": PREDICATES.get(self.predicate, ""),
            "object": self.object,
            "model": self.model,
            "model_revision": self.model_revision,
            "context": self.context,
            "gene_set": self.gene_set,
            "overlap": self.overlap,
            "n": self.n,
            "outcome": self.outcome,
            "manifest_sha256": self.manifest_sha256,
            "caveats": self.caveats,
            "evidence": self.evidence,
        }


def _subject_id(manifest: Manifest) -> tuple[str, str]:
    """The best stable identifier available for what was done to the cell."""
    p = manifest.perturbation
    if p.inchikey:
        return f"INCHIKEY:{p.inchikey}", manifest.lead.drug or p.description
    if p.kind == "small_molecule" and p.smiles:
        return f"SMILES:{p.smiles}", manifest.lead.drug or p.description
    if p.genes:
        return f"GENE:{'+'.join(p.genes)}", f"{p.kind}: {', '.join(p.genes)}"
    return f"PERTURBATION:{p.description}", p.description


def claims_from_result(
    result: Result, manifest: Manifest, *, tool_version: str = ""
) -> list[Claim]:
    """Turn one evaluated manifest into the claim it supports.

    Exactly one claim per evaluation, including inconsistent and exhausted
    ones: a graph that stores only the tidy results is a biased record of
    what was tried. ``outcome`` travels with the claim so a consumer can
    filter, rather than the producer deciding what gets written down.
    """
    from . import __version__
    from .agreement import GeneSet

    subject, subject_label = _subject_id(manifest)
    agreement = result.agreement
    gene_set = agreement.gene_set if agreement is not None else GeneSet()

    caveats = [
        w for w in result.warnings if not w.startswith("experimental scoring")
    ]
    caveats.append(
        "In-silico prediction from a single model. Research lead, not a "
        "finding, and not medical advice."
    )
    if manifest.runner.quantization not in ("", "none"):
        caveats.append(
            f"Run under {manifest.runner.quantization} quantization, which can "
            "reorder a ranked prediction."
        )

    evidence = {
        "manifest_sha256": manifest.sha256(),
        "run_set_id": manifest.run_set_id,
        "record_path": result.record_path,
        "tool": f"cellgemma-agent-lab/{tool_version or __version__}",
        "backend": result.backend.get("mode", ""),
        "dialect": result.dialect.get("id", ""),
        "quantization": manifest.runner.quantization,
        "top_k": manifest.stopping.top_k,
        "overlap_by_block": []
        if agreement is None
        else list(agreement.overlap_by_block),
        "lead_claim_ids": list(manifest.lead.claim_ids),
        "hypothesis_declared_before_running": manifest.hypothesis.statement,
        "result_matched_declaration": result.against_declared_hypothesis,
    }

    return [
        Claim(
            subject=subject,
            subject_label=subject_label,
            predicate="predicted_gene_set_in_context",
            object=gene_set.id,
            model=manifest.model.repo,
            model_revision=manifest.model.revision,
            context=manifest.cell_context.name,
            gene_set=gene_set.to_dict(),
            overlap=None if agreement is None else round(agreement.overlap, 4),
            n=result.n_runs,
            outcome=result.outcome,
            manifest_sha256=manifest.sha256(),
            caveats=caveats,
            evidence=evidence,
        )
    ]


def result_sha256(result: Result) -> str:
    """A stable id for one result, so a graph can dedupe and diff.

    Covers what the run concluded, not how long it took, so re-ingesting the
    same record twice does not create two nodes.
    """
    payload = result.to_dict()
    for row in payload.get("per_run", []):
        row.pop("elapsed_s", None)
    payload.pop("record_path", None)
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
