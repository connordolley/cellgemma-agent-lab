"""Dialect registry: look one up by id, or add one at runtime.

Supporting a new model of this class is a new module here plus one line in the
registry.
"""

from __future__ import annotations

from .base import Dialect, describe, spec_sha256
from .cellgemma import CellGemmaDialect
from .signed_json import SignedJSONDialect

#: The dialect used when a manifest names none.
DEFAULT = "cellgemma-e4b/1"

_REGISTRY: dict[str, Dialect] = {}


def register(dialect: Dialect, *, replace: bool = False) -> Dialect:
    """Add a dialect. Refuses to shadow an existing id unless told to.

    Silently replacing a dialect would mean two runs recorded under one id
    were formatted differently, which is the one thing the id exists to
    prevent.
    """
    if dialect.id in _REGISTRY and not replace:
        raise ValueError(
            f"dialect {dialect.id!r} is already registered. Version the id "
            "(name/2) rather than replacing it, or pass replace=True."
        )
    _REGISTRY[dialect.id] = dialect
    return dialect


def get(dialect_id: str | None = None) -> Dialect:
    """The dialect for an id, or the default when the id is empty."""
    key = dialect_id or DEFAULT
    try:
        return _REGISTRY[key]
    except KeyError:
        from ..manifest import ManifestError

        raise ManifestError(
            f"unknown dialect {key!r}",
            path="model.dialect",
            expected=f"one of: {', '.join(sorted(_REGISTRY))}",
            got=key,
            fix=(
                "Run `cLab dialects` to list them, or register one at "
                "runtime with cell_lab.dialects.register()."
            ),
        ) from None


def available() -> list[dict[str, object]]:
    """Every registered dialect, as summaries."""
    return [
        {
            "id": d.id,
            "description": d.description,
            "requires_preamble": d.requires_preamble,
            "stop_tokens": list(d.stop_tokens),
            "spec_sha256": spec_sha256(d),
            "default": d.id == DEFAULT,
        }
        for d in sorted(_REGISTRY.values(), key=lambda d: d.id)
    ]


register(CellGemmaDialect())
register(SignedJSONDialect())

#: Aliases, so `from cell_lab import get_dialect` reads clearly at the top
#: level where `get` alone would not.
get_dialect = get
register_dialect = register
available_dialects = available

__all__ = [
    "available_dialects",
    "get_dialect",
    "register_dialect",
    "DEFAULT",
    "CellGemmaDialect",
    "Dialect",
    "SignedJSONDialect",
    "available",
    "describe",
    "get",
    "register",
    "spec_sha256",
]
