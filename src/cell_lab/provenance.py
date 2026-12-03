"""Turn a result into typed claims a knowledge graph can ingest.

Every evaluated manifest emits exactly one claim, including null and unstable
ones. The predicate states a transcriptional prediction, never efficacy, and
the evidence pointer is the manifest hash rather than a URL.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from .manifest import Manifest

if TYPE_CHECKING:  # pragma: no cover
    from .service import Result

SCHEMA = "cellgemma-agent-lab/claim/1"

#: What the predicates mean, kept here so a consumer can resolve them.
PREDICATES = {
    "predicted_reverses_signature_of": (
        "In the stated cell context, the model predicts this perturbation moves "
        "the transcriptome opposite to the disease signature. A prediction, not "
        "an observation, and not evidence of treatment."
    ),
    "predicted_no_effect_on": (
        "The predicted effect did not separate from the control in this context."
    ),
    "predicted_agreement_with": (
        "The model predicts this perturbation moves the transcriptome in the "
        "same direction as the disease signature, which is the wrong way."
    ),
    "unstable_in_context": (
        "Runs of the same manifest disagreed with each other. This is a "
        "statement about the context and the model, not about the perturbation."
    ),
}


@dataclass(frozen=True)
class Claim:
    """One typed edge with its evidence."""

    subject: str
    predicate: str
    object: str
    evidence: dict[str, Any]
    subject_label: str = ""
    object_label: str = ""
    context: str = ""
    value: float | None = None
    spread: float | None = None
    n: int = 0
    confidence: str = "low"
    caveats: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA,
            "subject": self.subject,
            "subject_label": self.subject_label,
            "predicate": self.predicate,
            "predicate_means": PREDICATES.get(self.predicate, ""),
            "object": self.object,
            "object_label": self.object_label,
            "context": self.context,
            "value": self.value,
            "spread": self.spread,
            "n": self.n,
            "confidence": self.confidence,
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


def _predicate(result: Result) -> str:
    if result.outcome == "unstable":
        return "unstable_in_context"
    if result.spread is None:
        return "predicted_no_effect_on"
    if result.outcome == "separated":
        return "predicted_reverses_signature_of"
    if result.spread.median < 0 and abs(result.spread.median) > result.spread.iqr:
        return "predicted_agreement_with"
    return "predicted_no_effect_on"


def _confidence(result: Result) -> str:
    """Deliberately coarse. Three words a reader cannot over-interpret.

    Nothing here earns "high". A single in-silico screen, however many runs it
    drew, is a reason to do an experiment rather than a reason to believe one.
    """
    if result.spread is None or result.n_runs < 4:
        return "none"
    if result.outcome == "unstable" or not result.spread.is_stable:
        return "none"
    if result.outcome == "separated" and result.control is not None:
        return "moderate"
    return "low"


def claims_from_result(
    result: Result, manifest: Manifest, *, tool_version: str = ""
) -> list[Claim]:
    """Turn one evaluated manifest into the claims it supports.

    Exactly one claim per evaluation, including the ones that found nothing.
    """
    from . import __version__

    subject, subject_label = _subject_id(manifest)
    spread = result.spread

    caveats = list(result.warnings)
    caveats.append(
        "In-silico prediction from a single model. Research lead, not a "
        "finding, and not medical advice."
    )
    if result.control is None:
        caveats.append("No control was run alongside this screen.")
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
        "model": manifest.model.repo,
        "model_revision": manifest.model.revision,
        "decoder": manifest.model.decoder,
        "backend": result.backend.get("mode", ""),
        "hypothesis_declared_before_running": manifest.hypothesis.statement,
        "result_matched_declaration": result.against_declared_hypothesis,
        "lead_claim_ids": list(manifest.lead.claim_ids),
    }

    return [
        Claim(
            subject=subject,
            subject_label=subject_label,
            predicate=_predicate(result),
            object=manifest.lead.disease
            or manifest.disease_signature.name
            or "UNSPECIFIED",
            object_label=manifest.disease_signature.name,
            context=manifest.cell_context.name,
            value=None if spread is None else round(spread.median, 4),
            spread=None if spread is None else round(spread.iqr, 4),
            n=result.n_runs,
            confidence=_confidence(result),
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
