"""The JSON contracts a calling harness can validate against.

Printed by ``cLab schema``. Deliberately small: the fields a consumer should
rely on, not every field that exists.
"""

from __future__ import annotations

from typing import Any

_GENE_SET = {
    "type": "object",
    "required": ["id", "sha256", "up", "down"],
    "description": (
        "Signed genes in the top k of a strict majority of runs, ordered by "
        "mean position. id is GENESET: plus the first 16 characters of sha256."
    ),
    "properties": {
        "id": {"type": "string"},
        "sha256": {"type": "string"},
        "up": {"type": "array", "items": {"type": "string"}},
        "down": {"type": "array", "items": {"type": "string"}},
    },
}

_EXPERIMENTAL_SCORING = {
    "description": (
        "EXPERIMENTAL, opt-in. The reversal score R across the runs. Its sign "
        "can depend on scored_with (docs/scoring-sensitivity.md). It decides "
        "nothing: not the outcome, not when sampling stopped, not the claim. "
        "Null unless experimental scoring was requested."
    ),
    "oneOf": [
        {"type": "null"},
        {
            "type": "object",
            "required": ["n", "median", "iqr", "scored_with"],
            "properties": {
                "n": {"type": "integer"},
                "median": {"type": "number"},
                "iqr": {"type": "number"},
                "low": {"type": "number"},
                "high": {"type": "number"},
                "scored_with": {
                    "type": "object",
                    "properties": {
                        "weight": {"type": "number", "minimum": 0},
                        "ramp": {"enum": ["linear", "exponential"]},
                        "half_life": {"type": "number", "minimum": 0},
                    },
                },
            },
        },
    ],
}

OUTCOMES = ["consistent", "inconsistent", "exhausted"]

RESULT_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "$id": "cellgemma-agent-lab/result/2",
    "title": "CellGemma Agent Lab evaluation result",
    "description": (
        "What one evaluated manifest produced. An inconsistent or exhausted "
        "result is still a valid result: read outcome and warnings."
    ),
    "type": "object",
    "required": [
        "schema",
        "run_set_id",
        "outcome",
        "n_runs",
        "reproducible",
        "agreement",
        "warnings",
        "claims",
    ],
    "properties": {
        "schema": {"const": "cellgemma-agent-lab/result/2"},
        "run_set_id": {"type": "string"},
        "manifest_sha256": {
            "type": "string",
            "description": "Identifies the exact inputs. Empty for a probe.",
        },
        "outcome": {
            "enum": OUTCOMES,
            "description": (
                "Read from run-to-run overlap J alone. consistent: J settled "
                "at or above stopping.overlap_min. inconsistent: J settled "
                "below it, a fact about the model in this context. exhausted: "
                "J was still moving when the run budget ran out, or there "
                "were never two usable runs. A probe is always exhausted."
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
                "model ran. The hypothesis is stated in terms of R, so this "
                "is undecided unless experimental scoring was requested."
            ),
        },
        "agreement": {
            "description": "Null when fewer than two runs parsed.",
            "oneOf": [
                {"type": "null"},
                {
                    "type": "object",
                    "required": ["n", "overlap", "overlap_by_block", "gene_set"],
                    "properties": {
                        "n": {"type": "integer"},
                        "overlap": {
                            "type": "number",
                            "description": (
                                "J: mean pairwise Jaccard overlap of the "
                                "runs' signed top-k genes."
                            ),
                        },
                        "overlap_by_block": {
                            "type": "array",
                            "items": {"type": "number"},
                            "description": "J after each block, in order.",
                        },
                        "settled": {"type": "boolean"},
                        "gene_set": _GENE_SET,
                        "judged_by": {
                            "type": "object",
                            "description": "top_k, overlap_min, overlap_tolerance.",
                        },
                    },
                },
            ],
        },
        "experimental_scoring": _EXPERIMENTAL_SCORING,
        "control": {"type": ["object", "null"]},
        "backend": {"type": "object"},
        "parse_failures": {"type": "array", "items": {"type": "string"}},
        "per_run": {"type": "array"},
        "record_path": {"type": "string"},
        "warnings": {
            "type": "array",
            "items": {"type": "string"},
            "description": (
                "The things that argue against the headline. A consumer that "
                "ignores this is reading the result wrong."
            ),
        },
        "claims": {"type": "array", "items": {"$ref": "cellgemma-agent-lab/claim/2"}},
    },
}

CLAIM_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "$id": "cellgemma-agent-lab/claim/2",
    "title": "CellGemma Agent Lab provenance claim",
    "description": (
        "One typed edge for ingestion into a knowledge graph: model M, "
        "revision R, predicts gene set G for perturbation P in context C, "
        "with run-to-run overlap J, under manifest hash H. Every evaluated "
        "manifest emits exactly one, whatever its outcome. It carries no "
        "reversal score, disease or confidence grade."
    ),
    "type": "object",
    "required": [
        "schema",
        "subject",
        "predicate",
        "object",
        "model",
        "model_revision",
        "context",
        "gene_set",
        "overlap",
        "n",
        "outcome",
        "manifest_sha256",
        "evidence",
    ],
    "properties": {
        "schema": {"const": "cellgemma-agent-lab/claim/2"},
        "subject": {
            "type": "string",
            "description": "P. INCHIKEY:, SMILES:, GENE: or PERTURBATION: prefixed.",
        },
        "subject_label": {"type": "string"},
        "predicate": {
            "enum": ["predicted_gene_set_in_context"],
            "description": (
                "A statement about model output in one cell context. No "
                "predicate asserts treatment or an effect on disease."
            ),
        },
        "predicate_means": {"type": "string"},
        "object": {"type": "string", "description": "G's id, GENESET: prefixed."},
        "model": {"type": "string", "description": "M, the model repo."},
        "model_revision": {
            "type": "string",
            "description": "R, the pinned revision. Empty if the manifest left it unpinned.",
        },
        "context": {"type": "string", "description": "C, the cell context."},
        "gene_set": _GENE_SET,
        "overlap": {
            "type": ["number", "null"],
            "description": "J. Null when fewer than two runs parsed.",
        },
        "n": {"type": "integer"},
        "outcome": {"enum": OUTCOMES},
        "manifest_sha256": {"type": "string", "description": "H."},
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
        "overlap": {"type": ["number", "null"]},
        "outcome": {"type": ["string", "null"]},
    },
}

ALL = {
    "result": RESULT_SCHEMA,
    "claim": CLAIM_SCHEMA,
    "progress": PROGRESS_SCHEMA,
}
