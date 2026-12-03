"""The JSON contracts a calling harness can validate against.

Printed by ``cLab schema``. Deliberately small: the fields a consumer should
rely on, not every field that exists.
"""

from __future__ import annotations

from typing import Any

RESULT_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "$id": "cellgemma-agent-lab/result/1",
    "title": "CellGemma Agent Lab evaluation result",
    "description": (
        "What one evaluated manifest produced. An unconvincing result is still "
        "a valid result: read outcome and warnings, not just the median."
    ),
    "type": "object",
    "required": [
        "schema",
        "run_set_id",
        "outcome",
        "n_runs",
        "reproducible",
        "spread",
        "warnings",
        "claims",
    ],
    "properties": {
        "schema": {"const": "cellgemma-agent-lab/result/1"},
        "run_set_id": {"type": "string"},
        "manifest_sha256": {
            "type": "string",
            "description": "Identifies the exact inputs. Empty for a probe.",
        },
        "outcome": {
            "enum": ["separated", "null", "unstable", "exhausted", "unscored"],
            "description": (
                "separated: cleared its control. null: did not. unstable: the "
                "runs disagreed with each other, which is a fact about the "
                "context. exhausted: the run budget ran out undecided. "
                "unscored: no signature, so nothing to settle."
            ),
        },
        "verdict": {"type": "string", "description": "One line for a human."},
        "n_runs": {"type": "integer", "minimum": 0},
        "reproducible": {
            "type": "boolean",
            "description": "False for a probe, which has no manifest behind it.",
        },
        "against_declared_hypothesis": {
            "enum": ["supported", "refuted", "undecided", "undeclared"],
            "description": (
                "Compares the result with the hypothesis recorded before the "
                "model ran."
            ),
        },
        "spread": {
            "description": "Null when there was no signature to score against.",
            "oneOf": [
                {"type": "null"},
                {
                    "type": "object",
                    "required": ["median", "iqr", "gene_overlap", "is_stable"],
                    "properties": {
                        "median": {"type": "number"},
                        "iqr": {"type": "number"},
                        "low": {"type": "number"},
                        "high": {"type": "number"},
                        "gene_overlap": {"type": "number"},
                        "is_stable": {"type": "boolean"},
                        "judged_by": {
                            "type": "object",
                            "description": "The thresholds this was judged by.",
                        },
                    },
                },
            ],
        },
        "control": {"type": ["object", "null"]},
        "backend": {"type": "object"},
        "parse_failures": {"type": "array", "items": {"type": "string"}},
        "per_run": {"type": "array"},
        "record_path": {"type": "string"},
        "warnings": {
            "type": "array",
            "items": {"type": "string"},
            "description": (
                "The things that argue against the headline number. A consumer "
                "that ignores this is reading the result wrong."
            ),
        },
        "claims": {"type": "array", "items": {"$ref": "cellgemma-agent-lab/claim/1"}},
    },
}

CLAIM_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "$id": "cellgemma-agent-lab/claim/1",
    "title": "CellGemma Agent Lab provenance claim",
    "description": (
        "One typed edge with its evidence, for ingestion into a knowledge "
        "graph. Every evaluated manifest emits exactly one, including the ones "
        "that found nothing: a graph that stores only hits is a biased record "
        "of what was tried."
    ),
    "type": "object",
    "required": ["schema", "subject", "predicate", "object", "evidence", "confidence"],
    "properties": {
        "schema": {"const": "cellgemma-agent-lab/claim/1"},
        "subject": {
            "type": "string",
            "description": "INCHIKEY:, SMILES:, GENE: or PERTURBATION: prefixed.",
        },
        "subject_label": {"type": "string"},
        "predicate": {
            "enum": [
                "predicted_reverses_signature_of",
                "predicted_no_effect_on",
                "predicted_agreement_with",
                "unstable_in_context",
            ],
            "description": (
                "No predicate asserts treatment. These are statements about a "
                "transcriptional prediction in one cell context."
            ),
        },
        "predicate_means": {"type": "string"},
        "object": {"type": "string", "description": "Disease id, Mondo where known."},
        "object_label": {"type": "string"},
        "context": {"type": "string", "description": "The cell context."},
        "value": {"type": ["number", "null"], "description": "Median reversal score."},
        "spread": {"type": ["number", "null"], "description": "Interquartile range."},
        "n": {"type": "integer"},
        "confidence": {
            "enum": ["none", "low", "moderate"],
            "description": (
                "Nothing earns 'high'. A single in-silico screen is a reason to "
                "run an experiment, not a reason to believe one."
            ),
        },
        "caveats": {"type": "array", "items": {"type": "string"}},
        "evidence": {
            "type": "object",
            "required": ["manifest_sha256", "tool"],
            "description": (
                "The manifest hash identifies the exact inputs. Prefer it to "
                "record_path, which is local and will rot."
            ),
        },
    },
}

PROGRESS_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "$id": "cellgemma-agent-lab/progress/1",
    "title": "CellGemma Agent Lab progress event",
    "description": (
        "One JSON object per line on stderr with --progress jsonl, for a "
        "caller that is a program rather than a person watching a terminal."
    ),
    "type": "object",
    "required": ["schema", "event"],
    "properties": {
        "schema": {"const": "cellgemma-agent-lab/progress/1"},
        "event": {"enum": ["started", "block", "control_done", "finished"]},
        "run_set_id": {"type": "string"},
        "n_runs": {"type": "integer"},
        "median": {"type": ["number", "null"]},
        "iqr": {"type": ["number", "null"]},
        "outcome": {"type": ["string", "null"]},
    },
}

ALL = {
    "result": RESULT_SCHEMA,
    "claim": CLAIM_SCHEMA,
    "progress": PROGRESS_SCHEMA,
}
