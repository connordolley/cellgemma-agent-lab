"""Load the bundled synthetic baselines and signatures.

They use real HGNC symbols so the tokenizer resolves them, but the rankings are
hand-assembled and measure nothing. Every preset is ``synthetic: true``, which
is part of the manifest hash, so a plumbing test can never pass for a result.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..manifest import CellContext, DiseaseSignature, ManifestError

DATA = Path(__file__).parent / "data"


def available() -> list[dict[str, Any]]:
    """Every bundled preset, as summaries rather than whole gene lists."""
    out = []
    for path in sorted(DATA.glob("*.json")):
        body = json.loads(path.read_text(encoding="utf-8"))
        inner = body.get("cell_context") or body.get("disease_signature") or {}
        entry = {
            "id": body["id"],
            "kind": body["kind"],
            "name": body["name"],
            "description": body["description"],
            "synthetic": body.get("synthetic", False),
            "note": body.get("note", ""),
        }
        if body["kind"] == "cell_context":
            entry["n_source_genes"] = len(inner.get("source_genes", ()))
        else:
            entry["n_up"] = len(inner.get("up", ()))
            entry["n_down"] = len(inner.get("down", ()))
        out.append(entry)
    return out


def _load(preset_id: str) -> dict[str, Any]:
    path = DATA / f"{preset_id}.json"
    if not path.is_file():
        known = ", ".join(p["id"] for p in available())
        raise ManifestError(
            f"unknown preset {preset_id!r}",
            path="preset",
            expected=f"one of: {known}",
            got=preset_id,
            fix="Run `cLab presets` to list them.",
        )
    return json.loads(path.read_text(encoding="utf-8"))


def cell_context(preset_id: str) -> CellContext:
    """A bundled baseline, already marked synthetic."""
    body = _load(preset_id)
    if body["kind"] != "cell_context":
        raise ManifestError(
            f"preset {preset_id!r} is a {body['kind']}, not a cell_context",
            path="preset",
            expected="a cell_context preset",
            got=body["kind"],
        )
    inner = dict(body["cell_context"])
    inner["source_genes"] = tuple(inner.get("source_genes", ()))
    inner["mean_shift_genes"] = tuple(inner.get("mean_shift_genes", ()))
    return CellContext(**inner)


def disease_signature(preset_id: str) -> DiseaseSignature:
    """A bundled signature, already marked synthetic."""
    body = _load(preset_id)
    if body["kind"] != "disease_signature":
        raise ManifestError(
            f"preset {preset_id!r} is a {body['kind']}, not a disease_signature",
            path="preset",
            expected="a disease_signature preset",
            got=body["kind"],
        )
    inner = dict(body["disease_signature"])
    inner["up"] = tuple(inner.get("up", ()))
    inner["down"] = tuple(inner.get("down", ()))
    return DiseaseSignature(**inner)


__all__ = ["available", "cell_context", "disease_signature", "DATA"]
