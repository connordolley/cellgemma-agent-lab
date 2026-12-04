"""The sampling loop: draw runs in blocks until run-to-run overlap stops moving.

Runs on a ``Screen``; a ``Manifest`` converts to one automatically. Every run is
kept, including the ones before the loop stopped.

The loop reads one number, J, the mean pairwise Jaccard overlap of the runs'
signed top-k genes. It has no scoring parameter in it, so nothing in the
decision to stop, or in the outcome, can be moved by how R is computed.

Outcomes:

- ``consistent``: J settled at or above ``stopping.overlap_min``.
- ``inconsistent``: J settled below it. A fact about the model in this
  context; drawing more samples is not the remedy.
- ``exhausted``: J was still moving when the run budget ran out, or there
  were never two usable runs to compare.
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
    """Sample in blocks until J settles or the budget runs out.

    After each block that adds a usable run, J is recomputed over every run so
    far. Once at least ``min_blocks_before_stopping`` blocks are drawn and J
    has moved by no more than ``overlap_tolerance`` since the previous block,
    the loop stops and calls the runs consistent or inconsistent against
    ``overlap_min``. A signature is not needed: agreement reads only the
    model's own output.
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
            overlap_tolerance=policy.overlap_tolerance,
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

    head = (
        f"{runset.outcome}: run-to-run overlap J {a.overlap:.2f} over {a.n} runs "
        f"(settle within {a.overlap_tolerance:.2f}, consistent at "
        f"{a.overlap_min:.2f}); consensus set of {len(a.gene_set)} genes"
    )
    if control is not None and control.agreement is not None:
        head += f"; control J {control.agreement.overlap:.2f}"
    if runset.spread is not None:
        head += f"; experimental R median {runset.spread.median:+.3f}"
    if runset.parse_failures:
        head += f"; {len(runset.parse_failures)} run(s) failed to parse"
    return head


def declared_outcome(runset: RunSet) -> str:
    """Compare what happened against what the manifest predicted beforehand.

    The hypothesis's direction and threshold are stated in terms of R, so they
    can be judged only under experimental scoring. Without it the answer is
    "undecided", which is true, rather than a verdict borrowed from a number
    that was not computed. A run with no manifest is "undeclared".
    """
    manifest = runset.manifest
    if manifest is None:
        return "undeclared"
    if runset.spread is None:
        return "undecided"

    hypothesis = manifest.hypothesis
    median = runset.spread.median
    if hypothesis.expected_direction == "reversal":
        return "supported" if median >= hypothesis.threshold else "refuted"
    if hypothesis.expected_direction == "none":
        return "supported" if median < hypothesis.threshold else "refuted"
    return "undecided"
