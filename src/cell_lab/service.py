"""The service surface: ``evaluate``, ``probe`` and ``reproduce``.

The calling agent owns the science: the lead, the hypothesis, the inputs, the
manifest and what to do with the result. This module owns execution and
evaluation: run the manifest the declared number of times, parse and rescore
every output, judge stability, and return a result plus a reproducible record.
It makes no scientific judgements and holds no state between calls.

The outcome is read from run-to-run overlap alone. The reversal score is
experimental and opt-in (``experimental_scoring=True``): it is reported beside
the result and never decides anything. See docs/scoring-sensitivity.md.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .agreement import Agreement, cross_overlap, jaccard, measure
from .dialects import describe as describe_dialect
from .loop import RunSet, judge, run_until_settled, verdict
from .manifest import (
    DecodingSpec,
    Manifest,
    ManifestError,
    StoppingPolicy,
    differences,
)
from .prompt import build_prompt, dialect_for
from .runners.base import Runner
from .runners.factory import describe_config
from .scaffold import is_placeholder_preamble
from .score import Spread, reversal_score, summarize
from .screen import Screen


@dataclass
class Result:
    """What the agent gets back. JSON-serializable, and complete.

    Everything the agent needs to decide its next step is here, including the
    things that argue against the headline: the run-to-run overlap and how it
    moved, the consensus gene set, the parse failures, and the warnings.

    ``spread`` is R across the runs, present only under experimental scoring
    and serialized as ``experimental_scoring``.
    """

    run_set_id: str
    outcome: str
    verdict: str
    agreement: Agreement | None
    n_runs: int
    against_declared_hypothesis: str
    reproducible: bool
    hypothesis_check: dict[str, Any] = field(default_factory=dict)
    spread: Spread | None = None
    manifest_sha256: str = ""
    control: dict[str, Any] | None = None
    parse_failures: list[str] = field(default_factory=list)
    per_run: list[dict[str, Any]] = field(default_factory=list)
    record_path: str = ""
    backend: dict[str, str] = field(default_factory=dict)
    dialect: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    claims: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "cellgemma-agent-lab/result/3",
            "run_set_id": self.run_set_id,
            "manifest_sha256": self.manifest_sha256,
            "outcome": self.outcome,
            "verdict": self.verdict,
            "n_runs": self.n_runs,
            "reproducible": self.reproducible,
            "against_declared_hypothesis": self.against_declared_hypothesis,
            "hypothesis_check": self.hypothesis_check,
            "agreement": None
            if self.agreement is None
            else self.agreement.to_dict(),
            "experimental_scoring": None
            if self.spread is None
            else self.spread.to_dict(),
            "control": self.control,
            "parse_failures": self.parse_failures,
            "per_run": self.per_run,
            "record_path": self.record_path,
            "backend": self.backend,
            "dialect": self.dialect,
            "warnings": self.warnings,
            "claims": self.claims,
        }


def _per_run(runset: RunSet) -> list[dict[str, Any]]:
    screen = runset.screen
    rows = []
    for i, (completion, prediction) in enumerate(
        zip(runset.completions, runset.predictions)
    ):
        row: dict[str, Any] = {
            "index": i,
            "seed": completion.seed,
            "elapsed_s": round(completion.elapsed_s, 3),
            "tokens": completion.tokens,
            "genes": len(prediction),
            "dropped_tokens": prediction.dropped,
            "out_of_vocab": list(prediction.out_of_vocab),
        }
        if runset.spread is not None:
            row["reversal_score"] = reversal_score(
                prediction, screen.up, screen.down, scoring=screen.scoring
            )
        rows.append(row)
    return rows


def _warnings(runset: RunSet) -> list[str]:
    """Things the agent should weigh before believing the headline number."""
    out: list[str] = []
    screen = runset.screen

    if runset.parse_failures:
        out.append(
            f"{len(runset.parse_failures)} of "
            f"{len(runset.completions)} runs failed to parse"
        )
    if runset.outcome == "inconsistent":
        out.append(
            "the runs disagree with each other: this is a fact about the "
            "model in this context, and drawing more samples is not the remedy"
        )
    if runset.outcome == "exhausted" and runset.agreement is not None:
        out.append(
            "the run budget ran out before run-to-run overlap reached the "
            "precision the manifest asked for, so the consensus gene set is "
            "provisional"
        )
    if (
        runset.agreement is not None
        and runset.agreement.half_width is not None
        and not runset.agreement.consistent_is_certain
    ):
        low, high = runset.agreement.interval
        out.append(
            f"J's confidence interval ({low:.2f} to {high:.2f}) straddles "
            f"overlap_min {runset.agreement.overlap_min}, so the "
            f"consistent/inconsistent label is not resolved by these runs"
        )
    agreement = runset.agreement
    if agreement is not None:
        genes = [len(p) for p in runset.predictions]
        if genes and min(genes) <= agreement.top_k:
            out.append(
                f"top_k is {agreement.top_k} but the shortest run emitted "
                f"{min(genes)} genes, so J is inflated toward 1.0: at k equal "
                f"to a run's length every pair of runs holds the same gene "
                f"set whatever the ranking (docs/overlap-sensitivity.md)"
            )
    if runset.spread is not None:
        out.append(
            "experimental scoring is on: R depends on the scoring block's "
            "weight and ramp and can change sign between settings "
            "(docs/scoring-sensitivity.md). It decided nothing here"
        )
    if not screen.is_reproducible:
        out.append("no manifest: this result is exploratory and not citable")

    manifest = screen.manifest
    if manifest is not None:
        synthetic = [
            name
            for name, part in (
                ("cell_context", manifest.cell_context),
                ("disease_signature", manifest.disease_signature),
            )
            if getattr(part, "synthetic", False)
        ]
        if synthetic:
            out.append(
                f"synthetic input(s): {', '.join(synthetic)}. This exercises the "
                "pipeline and measures nothing; the score is not a finding"
            )
        if is_placeholder_preamble(manifest.preamble):
            out.append(
                "the preamble is the scaffold placeholder, not the trained "
                "template: the model was not prompted in the format it learned"
            )
        if (
            not manifest.hypothesis.is_agreement_shaped
            and runset.spread is None
        ):
            out.append(
                "the hypothesis declares nothing checkable on the default "
                "path: set hypothesis.min_overlap or "
                "hypothesis.predicted_genes, or its threshold stays unchecked"
            )
    if runset.n and runset.n < 4:
        out.append(f"only {runset.n} usable runs: too few to read agreement from")

    mismatched = [
        c for c in runset.completions if c.extra.get("gene_list_mismatch")
    ]
    if mismatched:
        out.append(
            f"{len(mismatched)} run(s): the server's own gene lists disagree with "
            "its raw_response; scoring used raw_response"
        )

    top_k = screen.stopping.top_k
    truncated = [
        c
        for c in runset.completions
        if c.tokens and c.tokens >= screen.decoding.max_new_tokens
    ]
    short = [p for p in runset.predictions if len(p) < 2 * top_k]
    if truncated and short:
        out.append(
            f"{len(truncated)} run(s) hit the {screen.decoding.max_new_tokens}-token "
            f"cap and {len(short)} produced fewer than {2 * top_k} genes, so the "
            f"top-{top_k} that overlap compares may itself be cut short"
        )
    return out


def evaluate(
    manifest: Manifest,
    runner: Runner,
    *,
    control: Manifest | None = None,
    vocabulary: set[str] | None = None,
    record_dir: str | Path | None = None,
    on_exists: str = "refuse",
    on_block=None,
    experimental_scoring: bool = False,
) -> Result:
    """Run a manifest until run-to-run overlap settles, and record what came back.

    The manifest is the contract. The agent is responsible for producing a
    valid one, including the hypothesis and the refutation it declared before
    any model was called; this function refuses nothing and invents nothing.

    ``experimental_scoring`` adds the reversal score beside the result, for
    both arms. It changes no outcome, no stopping decision and no claim.
    """
    if record_dir is not None:
        from .record import check_destination

        check_destination(record_dir, manifest.run_set_id, on_exists)

    control_runset = None
    if control is not None:
        if build_prompt(control) == build_prompt(manifest):
            raise ManifestError(
                "the control sends the model the same prompt as the lead, so "
                "it tests nothing and would agree with it by construction",
                path="control",
                expected="a control differing in something the model sees",
                fix=(
                    "Change the cell context, the perturbation or the "
                    "preamble. Changing only the hypothesis is not enough: "
                    "the hypothesis never reaches the model."
                ),
            )
        control_runset = run_until_settled(runner, control, vocabulary=vocabulary)

    runset = run_until_settled(
        runner,
        manifest,
        vocabulary=vocabulary,
        on_block=on_block,
    )

    if experimental_scoring:
        for arm in (runset, control_runset):
            if arm is not None and arm.predictions and arm.screen.is_scored:
                arm.spread = summarize(
                    arm.predictions,
                    arm.screen.up,
                    arm.screen.down,
                    scoring=arm.screen.scoring,
                )

    verdict_on_declaration = judge(runset)

    result = Result(
        run_set_id=manifest.run_set_id,
        manifest_sha256=manifest.sha256(),
        outcome=runset.outcome,
        verdict=verdict(runset, control_runset),
        agreement=runset.agreement,
        spread=runset.spread,
        n_runs=runset.n,
        against_declared_hypothesis=verdict_on_declaration["verdict"],
        hypothesis_check=verdict_on_declaration,
        reproducible=True,
        parse_failures=runset.parse_failures,
        per_run=_per_run(runset),
        backend=describe_config(runner),
        dialect=describe_dialect(runset.screen.dialect),
        warnings=_warnings(runset),
    )

    if experimental_scoring and not runset.screen.is_scored:
        result.warnings.append(
            "experimental scoring was requested but the manifest has no "
            "disease signature, so there was nothing to score"
        )

    if control_runset is not None:
        result.control = _control_summary(control, control_runset, runset)
        summary = result.control
        if summary["arms_indistinguishable"]:
            varied = ", ".join(summary["varies"][:4]) or "nothing the model sees"
            result.warnings.append(
                f"the two arms overlap each other (cross J "
                f"{summary['cross_overlap']:.2f}) at least as much as the "
                f"lead overlaps itself (J {runset.agreement.overlap:.2f}), "
                f"though they differ in {varied}: on these runs J is reading "
                f"prompt stability rather than a response to what was varied"
            )
        if summary["varies_perturbation"] is False:
            result.warnings.append(
                "the control does not vary the perturbation, so cross_overlap "
                "does not test whether the model responds to the perturbation"
            )

    if record_dir is not None:
        from .record import write_record

        result.record_path = str(
            write_record(
                runset,
                record_dir,
                control=control_runset,
                runner_description=runner.describe(),
                on_exists=on_exists,
            )
        )

    from .provenance import claims_from_result

    result.claims = [c.to_dict() for c in claims_from_result(result, manifest)]

    if result.record_path:
        import json as _json

        record_file = Path(result.record_path) / "record.json"
        record = _json.loads(record_file.read_text(encoding="utf-8"))
        record["claims"] = result.claims
        record_file.write_text(
            _json.dumps(record, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    return result


def _control_summary(
    control: Manifest, control_runset: RunSet, runset: RunSet
) -> dict[str, Any]:
    """The control arm, described in the same terms as the lead.

    The number to read here is ``cross_overlap``: the mean Jaccard overlap of
    every lead run against every control run. Compared with each arm's own J,
    it says whether the model responded to the input that was varied at all.
    If two arms differ in the perturbation and overlap each other about as
    much as they overlap themselves, J is measuring prompt stability rather
    than a response to the perturbation, and that is checkable here with no
    ground truth and no external data.

    ``varies`` is the dotted paths where the two manifests differ, so the
    comparison names what was actually varied instead of trusting the label.
    """
    a, ca = runset.agreement, control_runset.agreement
    lead_manifest = runset.manifest
    varies = (
        differences(lead_manifest, control) if lead_manifest is not None else []
    )
    cross = (
        cross_overlap(
            runset.predictions,
            control_runset.predictions,
            k=runset.screen.stopping.top_k,
        )
        if runset.predictions and control_runset.predictions
        else None
    )
    within = [
        value
        for value in (
            None if a is None else a.overlap,
            None if ca is None else ca.overlap,
        )
        if value is not None
    ]
    indistinguishable = None
    if cross is not None and a is not None:
        margin = a.half_width or 0.0
        indistinguishable = cross >= a.overlap - margin

    out: dict[str, Any] = {
        "manifest_sha256": control.sha256(),
        "n_runs": control_runset.n,
        "outcome": control_runset.outcome,
        "overlap": None if ca is None else ca.overlap,
        "varies": varies,
        "varies_perturbation": any(v.startswith("perturbation") for v in varies),
        "cross_overlap": cross,
        "within_overlap_min": min(within) if within else None,
        "cross_vs_within_ratio": None
        if cross is None or not within or min(within) == 0
        else round(cross / min(within), 4),
        "arms_indistinguishable": indistinguishable,
        "gene_set": None if ca is None else ca.gene_set.to_dict(),
        "gene_set_jaccard_with_lead": None
        if a is None or ca is None
        else _set_jaccard(a, ca),
        "experimental_scoring": None
        if control_runset.spread is None
        else control_runset.spread.to_dict(),
    }
    return out


def _set_jaccard(a: Agreement, b: Agreement) -> float:
    def signed(g) -> list[str]:
        return [f"+{x}" for x in g.up] + [f"-{x}" for x in g.down]

    return jaccard(signed(a.gene_set), signed(b.gene_set))


def probe(
    prompt: str,
    runner: Runner,
    *,
    n: int = 1,
    decoding: DecodingSpec | None = None,
    vocabulary: set[str] | None = None,
) -> Result:
    """Run a bare prompt and show what came back.

    For looking at the model rather than testing anything: checking the output
    format, timing a backend, seeing whether a quantization produces sane gene
    symbols. No manifest, no hypothesis, no score, and the result says plainly
    that it is not citable.
    """
    from .loop import draw

    screen = Screen.ad_hoc(
        prompt,
        decoding=decoding,
        stopping=StoppingPolicy(block_size=n, max_runs=n),
    )
    runset = draw(runner, screen, count=n, vocabulary=vocabulary)
    if runset.n >= 2:
        policy = screen.stopping
        runset.agreement = measure(
            runset.predictions,
            top_k=policy.top_k,
            overlap_min=policy.overlap_min,
            overlap_precision=policy.overlap_precision,
        )
    # A probe draws a fixed count with no stopping rule, so it always ends
    # with its budget spent.
    runset.outcome = "exhausted"

    return Result(
        run_set_id=screen.id,
        outcome="exhausted",
        verdict=verdict(runset),
        agreement=runset.agreement,
        n_runs=runset.n,
        against_declared_hypothesis="undeclared",
        reproducible=False,
        hypothesis_check={"verdict": "undeclared", "parts": [], "why": "no manifest"},
        parse_failures=runset.parse_failures,
        per_run=_per_run(runset),
        backend=describe_config(runner),
        dialect=describe_dialect(screen.dialect),
        warnings=_warnings(runset),
    )


def reproduce(
    record_path: str | Path,
    runner: Runner,
    *,
    vocabulary: set[str] | None = None,
    record_dir: str | Path | None = None,
    on_exists: str = "replay",
    experimental_scoring: bool = False,
) -> dict[str, Any]:
    """Re-run the manifest inside an existing record and compare.

    This is the point of pinning everything. Note that agreement is a tolerance
    band, not equality: sampling at temperature 0.7, and differences in GPU,
    dtype and kernel versions, mean two honest runs of the same manifest never
    produce identical numbers.
    """
    record_path = Path(record_path)
    manifest_path = (
        record_path / "manifest.json" if record_path.is_dir() else record_path
    )
    manifest = Manifest.load(manifest_path)

    control = None
    if record_path.is_dir() and (record_path / "control-manifest.json").exists():
        control = Manifest.load(record_path / "control-manifest.json")

    fresh = evaluate(
        manifest,
        runner,
        control=control,
        vocabulary=vocabulary,
        record_dir=record_dir,
        on_exists=on_exists,
        experimental_scoring=experimental_scoring,
    )

    original: dict[str, Any] = {}
    record_json = record_path / "record.json" if record_path.is_dir() else None
    if record_json is not None and record_json.exists():
        import json

        original = json.loads(record_json.read_text(encoding="utf-8"))

    dialect_drift: dict[str, Any] | None = None
    recorded_dialect = (original.get("dialect") or {}) if original else {}
    if recorded_dialect:
        current = fresh.dialect
        if recorded_dialect.get("id") != current.get("id"):
            dialect_drift = {
                "kind": "different_dialect",
                "recorded": recorded_dialect.get("id"),
                "current": current.get("id"),
                "detail": (
                    "the record was formatted by a different dialect; these "
                    "are not the same experiment"
                ),
            }
        elif recorded_dialect.get("spec_sha256") != current.get("spec_sha256"):
            dialect_drift = {
                "kind": "same_id_different_spec",
                "id": current.get("id"),
                "recorded_spec_sha256": recorded_dialect.get("spec_sha256"),
                "current_spec_sha256": current.get("spec_sha256"),
                "detail": (
                    "the dialect implementation changed without a version "
                    "bump, so the prompt or the parsing may differ"
                ),
            }

    original_control = (original.get("control") or {}) if original else {}
    if original_control and control is None:
        control_note = (
            "The record reports a control but does not carry its manifest, so "
            "this replay ran the lead arm only and is not comparable to the "
            "original as a whole. Re-run evaluate with --control to rebuild it."
        )
    elif not original_control:
        control_note = (
            "The original record had no control, so neither does this replay."
        )
    else:
        control_note = (
            "Both arms were replayed from the record's own manifests, so the "
            "comparison matches the original."
        )

    original_agreement = (original.get("agreement") or {}) if original else {}
    fresh_agreement = fresh.agreement
    overlap_delta = None
    gene_set_jaccard = None
    if original_agreement and fresh_agreement is not None:
        overlap_delta = abs(
            fresh_agreement.overlap - original_agreement.get("overlap", 0.0)
        )
        recorded = original_agreement.get("gene_set") or {}
        gene_set_jaccard = jaccard(
            [f"+{g}" for g in recorded.get("up", ())]
            + [f"-{g}" for g in recorded.get("down", ())],
            [f"+{g}" for g in fresh_agreement.gene_set.up]
            + [f"-{g}" for g in fresh_agreement.gene_set.down],
        )

    original_spread = (
        (original.get("experimental_scoring") or {}) if original else {}
    )
    median_delta = None
    if original_spread and fresh.spread is not None:
        median_delta = abs(fresh.spread.median - original_spread.get("median", 0.0))

    return {
        "schema": "cellgemma-agent-lab/reproduction/1",
        "manifest_sha256": manifest.sha256(),
        "original_outcome": original.get("outcome") if original else None,
        "fresh_outcome": fresh.outcome,
        "original_overlap": original_agreement.get("overlap"),
        "fresh_overlap": None if fresh_agreement is None else fresh_agreement.overlap,
        "overlap_delta": overlap_delta,
        "gene_set_jaccard": gene_set_jaccard,
        "original_median": original_spread.get("median"),
        "fresh_median": None if fresh.spread is None else fresh.spread.median,
        "median_delta": median_delta,
        "original_environment": (original.get("environment") or {}),
        "fresh_environment": runner.describe(),
        "dialect": fresh.dialect,
        "recorded_dialect": recorded_dialect or None,
        "dialect_drift": dialect_drift,
        "comparable": dialect_drift is None
        and not (original_control and control is None),
        "replayed_record": str(record_path),
        "replay_path": fresh.record_path,
        "control_replayed": control is not None,
        "control_note": control_note,
        "original_control_overlap": original_control.get("overlap"),
        "fresh_control_overlap": (fresh.control or {}).get("overlap"),
        "original_cross_overlap": original_control.get("cross_overlap"),
        "fresh_cross_overlap": (fresh.control or {}).get("cross_overlap"),
        "note": (
            "Agreement is a tolerance band, not equality. Sampling and hardware "
            "differences move the last decimals even when nothing is wrong. With "
            "a fixed seed base it is exact, and then this re-tests the plumbing, "
            "not the instability: the same seeds cannot move the spread."
        ),
        "result": fresh.to_dict(),
    }


#: Measured on google/cellgemma-e4b in bfloat16: 1911 genes from 4096 tokens
#: and 128 from 256, i.e. about 2.14 tokens per gene.
GENES_PER_TOKEN = 1 / 2.14

#: Measured on one NVIDIA L4 in bfloat16, flat across a 256-token and a
#: 4096-token run. Only an order-of-magnitude guide on other hardware.
TOKENS_PER_SECOND_L4 = 10.6


def rendered_prompt(manifest: Manifest, *, wrap_turns: bool = True) -> dict[str, Any]:
    """The exact bytes this manifest sends the model, and their hash.

    For comparing a lead against its control: two manifests can differ in
    fields the model never sees, so the prompt hash is what says whether the
    control tests anything.
    """
    import hashlib

    prompt = build_prompt(manifest, wrap_turns=wrap_turns)
    return {
        "schema": "cellgemma-agent-lab/prompt/1",
        "run_set_id": manifest.run_set_id,
        "manifest_sha256": manifest.sha256(),
        "dialect": describe_dialect(dialect_for(manifest)),
        "wrap_turns": wrap_turns,
        "characters": len(prompt),
        "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
        "prompt": prompt,
    }


def validate(manifest: Manifest) -> dict[str, Any]:
    """Check a manifest without spending any GPU time.

    Worth calling first from an agent loop: it catches a missing refutation, a
    perturbation with no structure or an empty preamble in milliseconds.
    """
    prompt = build_prompt(manifest)

    expected_genes = int(manifest.decoding.max_new_tokens * GENES_PER_TOKEN)
    top_k = manifest.stopping.top_k
    advisories: list[str] = []
    if expected_genes < 2 * top_k:
        needed = int((2 * top_k) / GENES_PER_TOKEN) + 1
        advisories.append(
            f"decoding.max_new_tokens={manifest.decoding.max_new_tokens} yields "
            f"about {expected_genes} genes, short of the {2 * top_k} that a "
            f"top-{top_k} overlap needs. Raise it to about {needed}, or lower "
            f"stopping.top_k. The model does not stop on its own, so this cap "
            f"alone decides the list length. J rises with k and reaches 1.0 "
            f"when k covers the whole emitted list, so too large a k inflates "
            f"it (docs/overlap-sensitivity.md)."
        )
    if not manifest.hypothesis.is_agreement_shaped:
        advisories.append(
            "the hypothesis declares only a reversal-score threshold, which "
            "is experimental and not computed by default, so nothing it "
            "declares will be checked on a default run. Add "
            "hypothesis.min_overlap (a J you predict) or "
            "hypothesis.predicted_genes (signed genes you predict will be in "
            "the consensus set)."
        )
    if manifest.cell_context.synthetic or manifest.disease_signature.synthetic:
        advisories.append(
            "synthetic input(s): this manifest exercises the pipeline and "
            "measures nothing."
        )
    if is_placeholder_preamble(manifest.preamble):
        advisories.append(
            "the preamble is the scaffold placeholder: the model will be "
            "prompted in a format it never saw."
        )

    return {
        "schema": "cellgemma-agent-lab/validation/1",
        "ok": True,
        "advisories": advisories,
        "run_set_id": manifest.run_set_id,
        "manifest_sha256": manifest.sha256(),
        "hypothesis": manifest.hypothesis.statement,
        "refutation": manifest.hypothesis.refutation,
        "declares": {
            "min_overlap": manifest.hypothesis.min_overlap,
            "predicted_genes": list(manifest.hypothesis.predicted_genes),
            "predicted_genes_mode": manifest.hypothesis.predicted_genes_mode,
            "reversal_threshold": manifest.hypothesis.threshold,
            "checkable_by_default": manifest.hypothesis.is_agreement_shaped,
        },
        "prompt_characters": len(prompt),
        "source_genes": len(manifest.cell_context.source_genes),
        "signature_genes": len(manifest.disease_signature.up)
        + len(manifest.disease_signature.down),
        "planned_runs": f"{manifest.stopping.block_size} at a time, "
        f"up to {manifest.stopping.max_runs}",
        "expected_genes_per_run": expected_genes,
        "estimated_seconds_per_run": round(
            manifest.decoding.max_new_tokens / TOKENS_PER_SECOND_L4, 1
        ),
    }
