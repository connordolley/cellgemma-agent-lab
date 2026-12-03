"""The sampling loop: draw runs in blocks until the result settles or clearly won't.

Runs on a ``Screen``; a ``Manifest`` converts to one automatically. Every run is
kept, including the ones before the loop stopped.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from .manifest import Manifest
from .parse import ParseError, Prediction
from .runners.base import Completion, Runner
from .score import Spread, mean_pairwise_top_overlap, separated_from, summarize
from .screen import Screen, as_screen

Outcome = str


@dataclass
class RunSet:
    """Every run of one screen, and what they came to together."""

    screen: Screen
    completions: list[Completion] = field(default_factory=list)
    predictions: list[Prediction] = field(default_factory=list)
    parse_failures: list[str] = field(default_factory=list)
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
    control: RunSet | Spread | None = None,
    vocabulary: set[str] | None = None,
    on_block: Callable[[RunSet], None] | None = None,
) -> RunSet:
    """Sample in blocks until the result settles or the budget runs out.

    "separated" means the band cleared the control and the runs agree, so more
    samples would not change the decision. "unstable" means the runs disagree
    badly enough that more of them is the wrong remedy.

    An unscored screen, with no signature, runs its budget and reports
    "unscored". There is nothing to settle, which is the right answer when the
    point was to look at the output rather than to test anything.
    """
    screen = as_screen(target)
    policy = screen.stopping
    control_spread = control.spread if isinstance(control, RunSet) else control

    runset = RunSet(screen=screen)
    drawn = 0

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

        if not runset.predictions:
            continue

        if not screen.is_scored:
            if on_block is not None:
                on_block(runset)
            continue

        runset.spread = summarize(
            runset.predictions,
            screen.up,
            screen.down,
            top_k=policy.top_k,
            iqr_max=policy.stable_iqr_max,
            overlap_min=policy.stable_overlap_min,
        )
        if on_block is not None:
            on_block(runset)

        if drawn < policy.min_blocks_before_stopping * policy.block_size:
            continue

        if not runset.spread.is_stable:
            runset.outcome = "unstable"
            return runset
        if control_spread is not None:
            if separated_from(runset.spread, control_spread):
                runset.outcome = "separated"
                return runset
            if separated_from(control_spread, runset.spread) or _overlaps(
                runset.spread, control_spread
            ):
                runset.outcome = "null"
                return runset

    if not screen.is_scored:
        runset.outcome = "unscored"
    elif runset.spread is not None and not runset.spread.is_stable:
        runset.outcome = "unstable"
    return runset


def _overlaps(a: Spread, b: Spread) -> bool:
    """Whether two interquartile bands sit on top of each other."""
    a_low, a_high = a.median - a.iqr / 2, a.median + a.iqr / 2
    b_low, b_high = b.median - b.iqr / 2, b.median + b.iqr / 2
    return a_low <= b_high and b_low <= a_high


def verdict(runset: RunSet, control: RunSet | None = None) -> str:
    """One line a human or an agent can act on."""
    if not runset.predictions:
        return "no usable runs: every sample failed to parse"

    if runset.spread is None:
        overlap = mean_pairwise_top_overlap(runset.predictions)
        genes = sum(len(p) for p in runset.predictions) / len(runset.predictions)
        return (
            f"unscored: {len(runset.predictions)} runs, {genes:.0f} genes each on "
            f"average, top-gene overlap {overlap:.2f}; no signature to score against"
        )

    s = runset.spread
    head = (
        f"{runset.outcome}: R median {s.median:+.3f}, IQR {s.iqr:.3f}, "
        f"gene overlap {s.gene_overlap:.2f} over {s.n} runs"
    )
    if control is not None and control.spread is not None:
        head += f"; control median {control.spread.median:+.3f}"
    if runset.parse_failures:
        head += f"; {len(runset.parse_failures)} run(s) failed to parse"
    return head


def declared_outcome(runset: RunSet) -> str:
    """Compare what happened against what the manifest predicted beforehand.

    This is the point of recording the hypothesis in a manifest: the record
    shows whether the result matched the prediction made before the model ran.
    A run with no manifest has nothing to be judged against, which is reported
    as "undeclared" rather than quietly passing.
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
