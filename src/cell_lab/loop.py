"""The sampling loop: draw runs in blocks until run-to-run overlap stops moving.

Runs on a ``Screen``; a ``Manifest`` converts to one automatically. Every run is
kept, including the ones before the loop stopped.

The loop reads one number, J, the mean pairwise Jaccard overlap of the runs'
signed top-k genes. It has no scoring parameter in it, so nothing in the
decision to stop, or in the outcome, can be moved by how R is computed.

It stops on precision, not on a difference between blocks: J is a mean over
n(n-1)/2 pairs, so a block-to-block change shrinks as n grows whatever the
model does, and a rule reading that change fires eventually even for a
maximally inconsistent model. Sampling stops when J's jackknife 95%
confidence half-width falls to ``stopping.overlap_precision``.

Outcomes:

- ``consistent``: J reached the asked-for precision, at or above
  ``stopping.overlap_min``.
- ``inconsistent``: J reached that precision below it. A fact about the model
  in this context; drawing more samples is not the remedy.
- ``exhausted``: J was not that precise when the run budget ran out, or there
  were never three usable runs to read a spread from.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from .manifest import Manifest
from .parse import ParseError, Prediction
from .runners.base import Completion, Runner
from .agreement import Agreement, measure
from .score import Spread
from .screen import Screen, as_screen

Outcome = str

#: Every outcome a run set can end in.
OUTCOMES = ("consistent", "inconsistent", "exhausted")


@dataclass
class RunSet:
    """Every run of one screen, and what they came to together."""

    screen: Screen
    completions: list[Completion] = field(default_factory=list)
    predictions: list[Prediction] = field(default_factory=list)
    parse_failures: list[str] = field(default_factory=list)
    agreement: Agreement | None = None
    #: R across the runs, only under experimental scoring. Never decides anything.
    spread: Spread | None = None
    outcome: Outcome = "exhausted"

    @property
    def n(self) -> int:
        return len(self.predictions)

    @property
    def manifest(self) -> Manifest | None:
        """The experiment behind this run set, if there was one."""
        return self.screen.manifest

    @property
    def is_reproducible(self) -> bool:
        return self.screen.is_reproducible


def draw(
    runner: Runner,
    target: Screen | Manifest,
    *,
    count: int,
    seed_offset: int = 0,
    vocabulary: set[str] | None = None,
    into: RunSet | None = None,
) -> RunSet:
    """Draw ``count`` samples and parse them, keeping failures rather than hiding them."""
    screen = as_screen(target)
    runset = into or RunSet(screen=screen)
    decoding = screen.decoding

    for i in range(count):
        seed = decoding.seed_base + seed_offset + i
        completion = runner.generate(
            screen.prompt,
            seed=seed,
            temperature=decoding.temperature,
            max_new_tokens=decoding.max_new_tokens,
        )
        runset.completions.append(completion)
        try:
            runset.predictions.append(
                screen.dialect.parse(completion.text, vocabulary=vocabulary)
            )
        except ParseError as exc:
            runset.parse_failures.append(f"seed {seed}: {exc}")

    return runset


def run_until_settled(
    runner: Runner,
    target: Screen | Manifest,
    *,
    vocabulary: set[str] | None = None,
    on_block: Callable[[RunSet], None] | None = None,
) -> RunSet:
    """Sample in blocks until J is known precisely enough, or the budget runs out.

    After each block that adds a usable run, J and its jackknife confidence
    half-width are recomputed over every run so far. Once at least
    ``min_blocks_before_stopping`` blocks are drawn and that half-width is
    within ``overlap_precision``, the loop stops and calls the runs consistent
    or inconsistent against ``overlap_min``. A signature is not needed:
    agreement reads only the model's own output.
    """
    screen = as_screen(target)
    policy = screen.stopping

    runset = RunSet(screen=screen)
    drawn = 0
    history: list[float] = []
    counted = 0

    while drawn < policy.max_runs:
        block = min(policy.block_size, policy.max_runs - drawn)
        draw(
            runner,
            screen,
            count=block,
            seed_offset=drawn,
            vocabulary=vocabulary,
            into=runset,
        )
        drawn += block

        if runset.n < 2 or runset.n == counted:
            if on_block is not None:
                on_block(runset)
            continue
        counted = runset.n

        runset.agreement = measure(
            runset.predictions,
            top_k=policy.top_k,
            overlap_min=policy.overlap_min,
            overlap_precision=policy.overlap_precision,
            history=history,
        )
        history = list(runset.agreement.overlap_by_block)
        if on_block is not None:
            on_block(runset)

        if drawn < policy.min_blocks_before_stopping * policy.block_size:
            continue
        if runset.agreement.settled:
            runset.outcome = (
                "consistent" if runset.agreement.consistent else "inconsistent"
            )
            return runset

    runset.outcome = "exhausted"
    return runset


def verdict(runset: RunSet, control: RunSet | None = None) -> str:
    """One line a human or an agent can act on."""
    if not runset.predictions:
        return "exhausted: no usable runs, every sample failed to parse"

    a = runset.agreement
    if a is None:
        return (
            f"{runset.outcome}: {runset.n} usable run(s), too few to measure "
            "run-to-run overlap"
        )

    precision = (
        "precision not yet readable"
        if a.half_width is None
        else f"+/-{a.half_width:.3f}"
    )
    head = (
        f"{runset.outcome}: run-to-run overlap J {a.overlap:.2f} {precision} "
        f"over {a.n} runs at top_k {a.top_k} (consistent at "
        f"{a.overlap_min:.2f}); consensus set of {len(a.gene_set)} genes"
    )
    if not a.consistent_is_certain and a.half_width is not None:
        head += "; J's interval straddles the threshold"
    if control is not None and control.agreement is not None:
        head += f"; control J {control.agreement.overlap:.2f}"
    if runset.spread is not None:
        head += f"; experimental R median {runset.spread.median:+.3f}"
    if runset.parse_failures:
        head += f"; {len(runset.parse_failures)} run(s) failed to parse"
    return head


def judge(runset: RunSet) -> dict:
    """Check what happened against what the manifest declared, part by part.

    Returns the parts checked, each with what was predicted, what was
    observed and whether it held. Agreement-shaped parts (``min_overlap``,
    ``predicted_genes``) are read from the model's own output, so they are
    checked on every evaluation. The score-shaped part is checked only when
    experimental scoring supplied R.
    """
    manifest = runset.manifest
    if manifest is None:
        return {"verdict": "undeclared", "parts": [], "why": "no manifest"}

    hypothesis = manifest.hypothesis
    agreement = runset.agreement
    parts: list[dict] = []

    if hypothesis.min_overlap is not None:
        if agreement is None:
            parts.append(
                {
                    "part": "min_overlap",
                    "predicted": f"J >= {hypothesis.min_overlap}",
                    "observed": None,
                    "held": None,
                    "why": "fewer than two usable runs, so J has no value",
                }
            )
        else:
            held = agreement.overlap >= hypothesis.min_overlap
            part = {
                "part": "min_overlap",
                "predicted": f"J >= {hypothesis.min_overlap}",
                "observed": round(agreement.overlap, 4),
                "held": held,
            }
            if (
                agreement.half_width is not None
                and abs(agreement.overlap - hypothesis.min_overlap)
                <= agreement.half_width
            ):
                part["why"] = (
                    "J is within its own confidence half-width of the "
                    "predicted value, so this part is too close to call"
                )
                part["held"] = None
            parts.append(part)

    if hypothesis.predicted_genes:
        from .agreement import contains

        if agreement is None:
            parts.append(
                {
                    "part": "predicted_genes",
                    "predicted": list(hypothesis.predicted_genes),
                    "observed": None,
                    "held": None,
                    "why": "no consensus set: too few usable runs",
                }
            )
        else:
            found = [
                token
                for token in hypothesis.predicted_genes
                if contains(agreement.gene_set, token)
            ]
            missing = [t for t in hypothesis.predicted_genes if t not in found]
            held = (
                not missing
                if hypothesis.predicted_genes_mode == "all"
                else bool(found)
            )
            parts.append(
                {
                    "part": "predicted_genes",
                    "mode": hypothesis.predicted_genes_mode,
                    "predicted": list(hypothesis.predicted_genes),
                    "observed": {"in_consensus": found, "absent": missing},
                    "held": held,
                }
            )

    if runset.spread is not None:
        median = runset.spread.median
        direction = hypothesis.expected_direction
        if direction == "reversal":
            held = median >= hypothesis.threshold
        elif direction == "none":
            held = median < hypothesis.threshold
        else:
            held = None
        parts.append(
            {
                "part": "reversal_score",
                "experimental": True,
                "predicted": f"{direction} R, threshold {hypothesis.threshold}",
                "observed": round(median, 4),
                "held": held,
            }
        )

    checked = [p for p in parts if p["held"] is not None]
    if not parts:
        return {
            "verdict": "undecided",
            "parts": [],
            "why": (
                "the hypothesis declares nothing that can be checked: set "
                "hypothesis.min_overlap or hypothesis.predicted_genes to "
                "declare something judged on the default path, or request "
                "experimental scoring to judge its reversal-score threshold"
            ),
        }
    if not checked:
        return {
            "verdict": "undecided",
            "parts": parts,
            "why": "nothing declared could be evaluated on these runs",
        }

    verdict_word = (
        "supported" if all(p["held"] for p in checked) else "refuted"
    )
    out = {"verdict": verdict_word, "parts": parts}
    if len(checked) < len(parts):
        out["why"] = "some declared parts could not be evaluated"
    return out


def declared_outcome(runset: RunSet) -> str:
    """One word: did the result match what the manifest declared beforehand?

    "supported" or "refuted" when something declared could be checked,
    "undecided" when nothing could, "undeclared" with no manifest. An
    agreement-shaped declaration is checked on the default path; a
    reversal-score threshold needs experimental scoring, because R is not
    computed otherwise.
    """
    return judge(runset)["verdict"]
