"""Write the record: the directory you hand to someone else.

Named by the manifest hash, holding the manifest, every raw completion, the
parsed predictions, the scores and the verdict. A record is never overwritten
in place; see ``on_exists``.
"""

from __future__ import annotations

import json
import platform
from datetime import datetime, timezone
from pathlib import Path

from .agreement import cross_overlap
from .dialects import describe as describe_dialect
from .manifest import differences
from .loop import RunSet, judge, verdict
from .score import reversal_score

#: What to do when a record for this manifest hash is already on disk.
ON_EXISTS = ("refuse", "replay", "overwrite")


class RecordExists(FileExistsError):
    """A record for this manifest hash is already on disk.

    Raised rather than overwriting, because the directory is keyed on the
    manifest hash: a second run of the same manifest lands on the same path,
    and a replay that carries less than the original (no control, say) would
    silently replace evidence that cannot be regenerated without the GPU time.
    """

    def __init__(self, path: Path):
        super().__init__(f"a record already exists at {path}")
        self.path = path

    def to_dict(self) -> dict:
        return {
            "detail": str(self),
            "path": str(self.path),
            "expected": "an empty destination, or an explicit on_exists",
            "fix": (
                "Pass on_exists='replay' to write beside it under replays/, "
                "or on_exists='overwrite' to replace it on purpose."
            ),
        }


def _destination(directory: str | Path, run_set_id: str, on_exists: str) -> tuple[Path, str]:
    """Where this record goes, and the record it replays if it is a replay."""
    if on_exists not in ON_EXISTS:
        raise ValueError(f"on_exists must be one of {ON_EXISTS}, got {on_exists!r}")
    root = Path(directory) / run_set_id
    if not (root / "record.json").exists():
        return root, ""
    if on_exists == "overwrite":
        return root, ""
    if on_exists == "refuse":
        raise RecordExists(root)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    replay = root / "replays" / stamp
    suffix = 1
    while (replay / "record.json").exists():
        replay = root / "replays" / f"{stamp}-{suffix}"
        suffix += 1
    return replay, str(root)


def check_destination(
    directory: str | Path, run_set_id: str, on_exists: str = "refuse"
) -> Path:
    """Where a record for this id would go, raising now rather than later.

    Called before generation starts. Without it the refusal arrives only once
    every run has finished, which on real hardware means the whole screen is
    paid for and then thrown away.
    """
    return _destination(directory, run_set_id, on_exists)[0]


def write_record(
    runset: RunSet,
    directory: str | Path,
    *,
    control: RunSet | None = None,
    runner_description: dict[str, str] | None = None,
    claims: list[dict] | None = None,
    on_exists: str = "refuse",
) -> Path:
    """Write the record and return its directory."""
    manifest = runset.manifest
    screen = runset.screen
    root, replay_of = _destination(directory, screen.id, on_exists)
    (root / "runs").mkdir(parents=True, exist_ok=True)

    if manifest is not None:
        manifest.save(root / "manifest.json")

    if control is not None and control.manifest is not None:
        control.manifest.save(root / "control-manifest.json")
    if control is not None:
        (root / "control-runs").mkdir(parents=True, exist_ok=True)
        for i, completion in enumerate(control.completions):
            (root / "control-runs" / f"{i:03d}.txt").write_text(
                completion.text, encoding="utf-8"
            )

    up, down = screen.up, screen.down
    per_run = []
    for i, (completion, prediction) in enumerate(
        zip(runset.completions, runset.predictions)
    ):
        (root / "runs" / f"{i:03d}.txt").write_text(completion.text, encoding="utf-8")
        per_run.append(
            {
                "index": i,
                "seed": completion.seed,
                "elapsed_s": round(completion.elapsed_s, 3),
                "tokens": completion.tokens,
                "backend": completion.backend,
                "genes": len(prediction),
                "dropped_tokens": prediction.dropped,
                "out_of_vocab": list(prediction.out_of_vocab),
                "reversal_score": reversal_score(
                    prediction, up, down, scoring=screen.scoring
                )
                if runset.spread is not None
                else None,
            }
        )

    spread = runset.spread
    agreement = runset.agreement
    summary = {
        "schema": "cellgemma-agent-lab/record/4",
        "replay_of": replay_of,
        "written_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "manifest_sha256": manifest.sha256() if manifest is not None else None,
        "run_set_id": screen.id,
        "reproducible": manifest is not None,
        "dialect": describe_dialect(screen.dialect),
        "hypothesis": None
        if manifest is None
        else {
            "statement": manifest.hypothesis.statement,
            "refutation": manifest.hypothesis.refutation,
            "expected_direction": manifest.hypothesis.expected_direction,
            "threshold": manifest.hypothesis.threshold,
            "min_overlap": manifest.hypothesis.min_overlap,
            "predicted_genes": list(manifest.hypothesis.predicted_genes),
            "predicted_genes_mode": manifest.hypothesis.predicted_genes_mode,
            "checkable_by_default": manifest.hypothesis.is_agreement_shaped,
            "declared_before_running": True,
        },
        "outcome": runset.outcome,
        "against_declared_hypothesis": judge(runset)["verdict"],
        "hypothesis_check": judge(runset),
        "agreement": None if agreement is None else agreement.to_dict(),
        "experimental_scoring": None if spread is None else spread.to_dict(),
        "control": None
        if control is None
        else {
            "n": control.n,
            "outcome": control.outcome,
            "overlap": None
            if control.agreement is None
            else control.agreement.overlap,
            "cross_overlap": None
            if not control.predictions or not runset.predictions
            else cross_overlap(
                runset.predictions,
                control.predictions,
                k=screen.stopping.top_k,
            ),
            "varies": []
            if manifest is None or control.manifest is None
            else differences(manifest, control.manifest),
            "gene_set": None
            if control.agreement is None
            else control.agreement.gene_set.to_dict(),
            "experimental_scoring": None
            if control.spread is None
            else control.spread.to_dict(),
            "manifest_sha256": None
            if control.manifest is None
            else control.manifest.sha256(),
            "manifest": None
            if control.manifest is None
            else control.manifest.to_dict(),
        },
        "parse_failures": runset.parse_failures,
        "runs": per_run,
        "verdict": verdict(runset, control),
        "claims": claims or [],
        "manifest": None if manifest is None else manifest.to_dict(),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            **(runner_description or {}),
        },
    }

    (root / "record.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (root / "README.md").write_text(_readme(summary), encoding="utf-8")
    return root


def _readme(summary: dict) -> str:
    agreement = summary["agreement"] or {}
    check = summary.get("hypothesis_check") or {}
    gene_set = agreement.get("gene_set") or {}
    spread = summary["experimental_scoring"]
    scoring_rows = (
        [
            f"| Experimental: median reversal score | {spread['median']:+.3f} |",
            f"| Experimental: interquartile range of R | {spread['iqr']:.3f} |",
        ]
        if spread
        else []
    )
    hypothesis = summary["hypothesis"]
    head = (
        [
            f"**Hypothesis.** {hypothesis['statement']}",
            "",
            f"**Declared refutation, written before the runs.** "
            f"{hypothesis['refutation']}",
        ]
        if hypothesis
        else [
            "**Exploratory run.** No manifest and no declared hypothesis, so "
            "this is a look at the model's output, not a result to cite.",
        ]
    )
    return "\n".join(
        [
            f"# CellLab run set {summary['run_set_id']}",
            "",
            *head,
            "",
            f"**Result.** {summary['verdict']}",
            "",
            f"Against the declared hypothesis: "
            f"**{summary['against_declared_hypothesis']}**."
            + (f" {check['why']}" if check.get("why") else ""),
            "",
            (
                f"Manifest sha256 `{summary['manifest_sha256']}`. "
                "Re-run it and compare; the agreement across runs is the "
                "result, never a single run."
                if summary["manifest_sha256"]
                else "No manifest, so nothing here can be reproduced by anyone else."
            ),
            "",
            "| | |",
            "| --- | --- |",
            f"| Outcome | {summary['outcome']} |",
            f"| Runs | {agreement.get('n', 0)} |",
            f"| Run-to-run overlap J (top_k "
            f"{(agreement.get('judged_by') or {}).get('top_k', '?')}) | "
            f"{agreement.get('overlap', float('nan')):.2f}"
            + (
                ""
                if agreement.get("half_width") is None
                else f" +/-{agreement['half_width']:.3f}"
            )
            + " |",
            f"| Consensus gene set | {len(gene_set.get('up', ()))} up, "
            f"{len(gene_set.get('down', ()))} down |",
            *scoring_rows,
            "",
            *(
                [
                    "R is experimental: its sign can depend on the scoring "
                    "block (docs/scoring-sensitivity.md). It decided nothing "
                    "here.",
                    "",
                ]
                if spread
                else []
            ),
            "Research leads, not findings, and not medical advice.",
            "",
        ]
    )
