"""A ``Screen`` is what the loop runs: a prompt, decoding settings, gene sets, a stopping rule.

A ``Manifest`` is what gets recorded, and produces a screen with its provenance
attached. Running without a manifest is fine; a record without one is marked
exploratory and not reproducible.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Iterable

from .manifest import DecodingSpec, Manifest, ScoringSpec, StoppingPolicy
from .prompt import build_prompt, dialect_for


@dataclass(frozen=True)
class Screen:
    """One prompt, sampled n times and scored against a signature."""

    prompt: str
    up: tuple[str, ...] = ()
    down: tuple[str, ...] = ()
    decoding: DecodingSpec = field(default_factory=DecodingSpec)
    stopping: StoppingPolicy = field(default_factory=StoppingPolicy)
    scoring: ScoringSpec = field(default_factory=ScoringSpec)
    label: str = ""
    manifest: Manifest | None = None
    #: The format the reply will be read with. Carried on the screen because
    #: the loop parses output and must not assume one model's conventions.
    dialect_id: str = ""

    @property
    def dialect(self):
        """The resolved dialect: the manifest's, this screen's, or the default."""
        from .dialects import get

        if self.manifest is not None:
            return dialect_for(self.manifest)
        return get(self.dialect_id)

    @classmethod
    def ad_hoc(
        cls,
        prompt: str,
        *,
        up: Iterable[str] = (),
        down: Iterable[str] = (),
        decoding: DecodingSpec | None = None,
        stopping: StoppingPolicy | None = None,
        scoring: ScoringSpec | None = None,
        label: str = "",
        dialect_id: str = "",
    ) -> Screen:
        """A screen with no experiment behind it.

        For exploration: seeing what the model returns, checking a parser
        against real output, timing a backend. Scoring is optional, because
        without a signature there is nothing to reverse; the loop will still
        sample and parse, and report how much the runs agree.
        """
        return cls(
            prompt=prompt,
            up=tuple(up),
            down=tuple(down),
            decoding=decoding or DecodingSpec(),
            stopping=stopping or StoppingPolicy(),
            scoring=scoring or ScoringSpec(),
            label=label or "ad hoc",
            dialect_id=dialect_id,
        )

    @classmethod
    def from_manifest(cls, manifest: Manifest) -> Screen:
        """The screen a manifest describes, carrying the manifest with it."""
        return cls(
            prompt=build_prompt(manifest),
            up=manifest.disease_signature.up,
            down=manifest.disease_signature.down,
            decoding=manifest.decoding,
            stopping=manifest.stopping,
            scoring=manifest.scoring,
            label=manifest.hypothesis.statement,
            manifest=manifest,
            dialect_id=manifest.model.dialect,
        )

    @property
    def is_scored(self) -> bool:
        """Whether there is a signature to score against at all."""
        return bool(self.up or self.down)

    @property
    def is_reproducible(self) -> bool:
        """Whether this run can be handed to someone else to repeat."""
        return self.manifest is not None

    @property
    def id(self) -> str:
        """A stable id: the manifest's when there is one, else the prompt's.

        An exploratory run still gets a repeatable id, so two pokes at the same
        prompt land in the same place. It is not a substitute for a manifest
        hash, because it pins the prompt and nothing around it.
        """
        if self.manifest is not None:
            return self.manifest.run_set_id
        digest = hashlib.sha256(
            (
                self.prompt
                + repr(self.decoding)
                + repr(self.stopping)
                + repr(self.scoring)
            ).encode("utf-8")
        ).hexdigest()
        return "adhoc-" + digest[:10]


def as_screen(target: Screen | Manifest) -> Screen:
    """Accept either, so callers never have to convert by hand."""
    return target if isinstance(target, Screen) else Screen.from_manifest(target)
