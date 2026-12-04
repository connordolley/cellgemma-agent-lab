"""Build a valid manifest from a few high-level arguments.

Fills the plumbing so the first end-to-end run is one command. It will not
invent the parts that carry scientific weight: the preamble stays empty unless
supplied, inputs default to flagged synthetic presets, and ``needs_attention``
lists what must be replaced before a run means anything.
"""

from __future__ import annotations

import hashlib
from dataclasses import replace
from pathlib import Path
from typing import Any

from . import presets
from .manifest import (
    CellContext,
    DecodingSpec,
    DiseaseSignature,
    Hypothesis,
    Lead,
    Manifest,
    ManifestError,
    ModelSpec,
    Perturbation,
    RunnerSpec,
    StoppingPolicy,
)

#: A stand-in preamble, used only when ``smoke=True``. It is deliberately
#: recognisable: the prompt builder accepts it so the plumbing can be exercised
#: end to end, and every result built on it carries a warning.
PLACEHOLDER_PREAMBLE = (
    "PLACEHOLDER PREAMBLE - NOT THE TRAINED TEMPLATE. This manifest exists to "
    "exercise the pipeline. Replace this text with the preamble copied "
    "verbatim from the model repo before reading anything into a score."
)

#: Any preamble carrying this marker is the scaffold's, not the model's.
PLACEHOLDER_MARKER = "PLACEHOLDER PREAMBLE"


def is_placeholder_preamble(preamble: str) -> bool:
    """Whether this text is the scaffold's stand-in rather than a real template.

    Judged by content, so supplying the placeholder through ``--preamble-file``
    is caught exactly like the scaffold generating it. ``init`` and ``validate``
    share this, so the two cannot disagree about the same manifest.
    """
    return PLACEHOLDER_MARKER in preamble


DEFAULT_CONTEXT = "toy-fibroblast"
DEFAULT_SIGNATURE = "toy-inflammatory"
CONTROL_CONTEXT = "toy-epithelial"


def file_sha256(path: str | Path) -> str:
    """The hash a manifest records for a baseline or signature file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _gene_list(path: str | Path) -> tuple[tuple[str, ...], str]:
    """Read a gene list: one symbol per line, or whitespace separated."""
    text = Path(path).read_text(encoding="utf-8")
    genes = tuple(
        token.strip().upper()
        for token in text.replace(",", " ").split()
        if token.strip()
    )
    if not genes:
        raise ManifestError(
            f"{path} contains no gene symbols",
            path="cell_context.source_genes",
            expected="one gene symbol per line",
            fix="Check the file; it parsed to an empty list.",
        )
    return genes, file_sha256(path)


def _describe(kind: str, name: str, cell_type: str) -> str:
    """The perturbation line the prompt carries, in the model's phrasing."""
    where = f" in {cell_type}" if cell_type else ""
    if kind == "small_molecule":
        return f"Compound {name}{where}"
    if kind == "crispr":
        return f"CRISPR knockout of {name}{where}"
    return f"Cytokine {name}{where}"


def scaffold(
    *,
    perturbation: str,
    cell_type: str = "",
    disease: str = "",
    smiles: str = "",
    kind: str = "small_molecule",
    genes: tuple[str, ...] = (),
    context_preset: str = DEFAULT_CONTEXT,
    signature_preset: str = DEFAULT_SIGNATURE,
    baseline_file: str | Path | None = None,
    signature_up_file: str | Path | None = None,
    signature_down_file: str | Path | None = None,
    preamble: str = "",
    revision: str = "",
    max_runs: int = 4,
    block_size: int = 2,
    max_new_tokens: int = 1024,
    backend: str = "",
    smoke: bool = False,
) -> tuple[Manifest, list[str]]:
    """Return a valid manifest and the list of fields still needing attention.

    ``perturbation`` is the only required argument. Everything else either has
    a sensible default or is left visibly unfilled.
    """
    attention: list[str] = []

    if baseline_file:
        source_genes, sha = _gene_list(baseline_file)
        context = CellContext(
            name=cell_type or Path(baseline_file).stem,
            source_genes=source_genes,
            sha256=sha,
            atlas=f"file:{Path(baseline_file).name}",
        )
    else:
        context = presets.cell_context(context_preset)
        if cell_type:
            context = replace(context, name=f"{cell_type} ({context.name})")
        attention.append(
            "cell_context: a synthetic preset. Replace with a real baseline "
            "from a pinned atlas query before the result means anything."
        )

    if signature_up_file or signature_down_file:
        up, up_sha = _gene_list(signature_up_file) if signature_up_file else ((), "")
        down, down_sha = (
            _gene_list(signature_down_file) if signature_down_file else ((), "")
        )
        signature = DiseaseSignature(
            name=disease or "signature from file",
            up=up,
            down=down,
            derivation="read from file",
            sha256=up_sha or down_sha,
        )
    else:
        signature = presets.disease_signature(signature_preset)
        if disease:
            signature = replace(signature, name=f"{disease} ({signature.name})")
        attention.append(
            "disease_signature: a synthetic preset. Replace with a real "
            "case-control comparison before the result means anything."
        )

    if not preamble and smoke:
        preamble = PLACEHOLDER_PREAMBLE
    if is_placeholder_preamble(preamble):
        attention.append(
            "preamble: a placeholder, not the trained template. Copy the real "
            "one verbatim from the model repo; until then the model is being "
            "prompted in a format it never saw."
        )
    elif not preamble:
        attention.append(
            "preamble: empty. Copy it verbatim from the model repo's prompt "
            "template; building a prompt without one raises."
        )
    if not revision:
        attention.append(
            "model.revision: empty. Pin the Hugging Face revision sha so the "
            "manifest identifies the weights that ran."
        )

    subject = disease or signature.name
    top_k = StoppingPolicy().top_k
    min_overlap = StoppingPolicy().overlap_min
    manifest = Manifest(
        lead=Lead(
            source="scaffold",
            drug=perturbation,
            disease=disease,
            targets=tuple(genes),
        ),
        hypothesis=Hypothesis(
            statement=(
                f"The model predicts a repeatable transcriptional response to "
                f"{perturbation}"
                + (f" in {cell_type}" if cell_type else "")
                + f", and that response opposes the {subject} signature."
            ),
            refutation=(
                f"Run-to-run overlap J settles below {min_overlap} at top_k "
                f"{top_k}, or, under experimental scoring, the median reversal "
                f"score does not clear the threshold."
            ),
            expected_direction="reversal",
            #: Agreement-shaped, so it is checked on the default path rather
            #: than waiting on an experimental score.
            min_overlap=min_overlap,
        ),
        perturbation=Perturbation(
            kind=kind,
            description=_describe(kind, perturbation, cell_type),
            smiles=smiles,
            genes=tuple(genes),
        ),
        cell_context=context,
        disease_signature=signature,
        model=ModelSpec(revision=revision),
        decoding=DecodingSpec(max_new_tokens=max_new_tokens),
        stopping=StoppingPolicy(block_size=block_size, max_runs=max_runs),
        runner=RunnerSpec(backend=backend) if backend else RunnerSpec(),
        preamble=preamble,
        notes=(
            "Scaffolded by `cLab init`. Check `needs_attention` before "
            "treating any result from this manifest as a finding."
        ),
    )
    if kind == "small_molecule" and not smiles:
        attention.append("perturbation.smiles: required for a small molecule.")
    return manifest, attention


def control_for(
    manifest: Manifest,
    *,
    name: str = "",
    vary: str = "cell_context",
    perturbation: str = "",
    smiles: str = "",
    genes: tuple[str, ...] = (),
) -> Manifest:
    """A matched control, varying exactly one thing the model sees.

    ``vary="perturbation"`` builds the arm that answers the question J cannot
    answer on its own: does the model respond to the drug, or is it
    reproducing the prompt? It needs a real second perturbation, supplied by
    the caller, because inventing a stand-in compound would be a scientific
    choice this function has no business making.

    ``vary="cell_context"`` (the default) swaps the baseline instead.

    It answers "would any input have scored this well?", so it changes exactly
    one thing. The context must differ from the lead's: the hypothesis never
    reaches the model, so changing only the wording gives a byte-identical
    prompt and a control that agrees perfectly while testing nothing.
    """
    if vary not in ("cell_context", "perturbation"):
        raise ManifestError(
            f"unknown control axis {vary!r}",
            path="vary",
            expected="'cell_context' or 'perturbation'",
            got=vary,
        )

    if vary == "perturbation":
        kind = manifest.perturbation.kind
        if kind == "small_molecule" and not smiles:
            raise ManifestError(
                "a perturbation control needs a second compound, and this "
                "function will not invent one",
                path="smiles",
                expected="the SMILES of a different compound to run as the control arm",
                fix=(
                    "Pass smiles= (and perturbation= for its name) with a "
                    "compound you chose on purpose, such as an inactive "
                    "analogue or an unrelated drug."
                ),
            )
        if kind in ("crispr", "cytokine") and not genes:
            raise ManifestError(
                f"a perturbation control for a {kind} arm needs different genes",
                path="genes",
                expected="one or more gene symbols for the control arm",
                fix="Pass genes= with the target(s) the control arm perturbs.",
            )
        label = perturbation or (smiles or ", ".join(genes))
        replacement = replace(
            manifest.perturbation,
            description=_describe(kind, label, manifest.cell_context.name),
            smiles=smiles or manifest.perturbation.smiles,
            inchikey="",
            genes=tuple(genes) or manifest.perturbation.genes,
        )
        if replacement == manifest.perturbation:
            raise ManifestError(
                "the control perturbation matches the lead's, so the arms "
                "would send the model the same prompt",
                path="perturbation",
                expected="a perturbation differing from the lead's",
                got=label,
            )
        return replace(
            manifest,
            lead=replace(manifest.lead, source=f"{manifest.lead.source}/control"),
            hypothesis=replace(
                manifest.hypothesis,
                statement=(
                    name
                    or f"{label} produces a different predicted response "
                    "than the lead perturbation in this context."
                ),
                refutation=(
                    "This arm's runs overlap the lead's about as much as "
                    "either arm overlaps itself, meaning the model did not "
                    "respond to which perturbation it was given."
                ),
                expected_direction="none",
                min_overlap=manifest.hypothesis.min_overlap,
            ),
            perturbation=replacement,
            notes=(
                "Perturbation control scaffolded by `cLab init`. Read "
                "control.cross_overlap: if it matches each arm's own J, "
                "overlap is measuring prompt stability."
            ),
        )

    preset_id = CONTROL_CONTEXT
    if manifest.cell_context.source_genes == presets.cell_context(
        preset_id
    ).source_genes:
        alternatives = [
            entry["id"]
            for entry in presets.available()
            if entry["kind"] == "cell_context" and entry["id"] != preset_id
        ]
        for candidate in alternatives:
            if (
                presets.cell_context(candidate).source_genes
                != manifest.cell_context.source_genes
            ):
                preset_id = candidate
                break
        else:
            raise ManifestError(
                "cannot build a control: every bundled baseline matches the "
                "lead's, so the control would be the same experiment",
                path="cell_context",
                expected="a lead whose baseline differs from some preset",
                fix=(
                    "Pass a real baseline with --baseline-file, or write the "
                    "control manifest yourself changing one input."
                ),
            )
    context = presets.cell_context(preset_id)
    return replace(
        manifest,
        lead=replace(manifest.lead, source=f"{manifest.lead.source}/control"),
        hypothesis=replace(
            manifest.hypothesis,
            statement=(
                name
                or (
                    f"{manifest.perturbation.description} does nothing in an "
                    "unrelated context."
                )
            ),
            refutation=(
                "This arm's runs overlap the lead's about as much as either "
                "arm overlaps itself, meaning the varied input changed "
                "nothing the model responded to."
            ),
            expected_direction="none",
        ),
        cell_context=context,
        notes="Control manifest scaffolded by `cLab init`.",
    )


def summary(manifest: Manifest, attention: list[str]) -> dict[str, Any]:
    """What `cLab init` reports: identity, and what is still placeholder."""
    return {
        "run_set_id": manifest.run_set_id,
        "manifest_sha256": manifest.sha256(),
        "synthetic_inputs": bool(
            manifest.cell_context.synthetic or manifest.disease_signature.synthetic
        ),
        "needs_attention": attention,
        "ready_for_a_real_run": not attention,
    }


__all__ = ["scaffold", "control_for", "summary", "file_sha256"]
