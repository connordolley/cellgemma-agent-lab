"""The dialect interface: render a screen into a prompt, parse the reply back.

A dialect is the only thing that knows a model's input and output format.
Scoring needs just a signed ranking from it, so any format that can produce one
qualifies. ``id`` is ``<name>/<version>`` and goes in the manifest;
``spec_sha256`` catches an implementation edited without a version bump.
"""

from __future__ import annotations

import hashlib
import json
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

if TYPE_CHECKING:  # pragma: no cover
    from ..manifest import Manifest
    from ..parse import Prediction


@runtime_checkable
class Dialect(Protocol):
    """What a model of this class needs in order to be driven.

    Implementations are stateless and cheap to construct: they hold format
    constants, not weights.
    """

    #: ``<name>/<version>``, e.g. ``cellgemma-e4b/1``.
    id: str

    #: Human-readable, for ``cLab dialects``.
    description: str

    #: Whether rendering requires ``manifest.preamble``. A model fine-tuned on
    #: an exact preamble cannot be prompted without it; one that takes
    #: structured input may not need any.
    requires_preamble: bool

    #: Tokens that should end generation, for a backend that can pass them.
    stop_tokens: tuple[str, ...]

    #: False when the rendered prompt already carries the turn wrapper.
    add_special_tokens: bool

    def render(self, manifest: Manifest, *, wrap: bool = True) -> str:
        """The prompt string for this manifest.

        ``wrap=False`` omits any chat/turn wrapper, for a backend that applies
        its own template.
        """
        ...

    def parse(
        self,
        text: str,
        *,
        vocabulary: frozenset[str] | set[str] | None = None,
        min_genes: int = 1,
    ) -> Prediction:
        """The reply as a ranked, signed gene list.

        Raises ``ParseError`` on malformed output rather than returning
        something that would score as a weak result.
        """
        ...

    def spec(self) -> dict[str, Any]:
        """The dialect's own parameters, as data. Used for drift detection."""
        ...


def spec_sha256(dialect: Dialect) -> str:
    """Hash of a dialect's spec, for the record to store."""
    payload = json.dumps(dialect.spec(), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def describe(dialect: Dialect) -> dict[str, Any]:
    """What a record and a result carry about the dialect that ran."""
    return {
        "id": dialect.id,
        "spec_sha256": spec_sha256(dialect),
        "requires_preamble": dialect.requires_preamble,
    }


__all__ = ["Dialect", "describe", "spec_sha256"]
