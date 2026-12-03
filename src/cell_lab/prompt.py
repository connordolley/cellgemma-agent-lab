"""Render a manifest as a prompt by asking the dialect it names.

No template lives here. ``PromptError`` is a ``ManifestError``, so a prompt that
cannot be built reaches the caller with a field path.
"""

from __future__ import annotations

from .manifest import Manifest, ManifestError


class PromptError(ManifestError):
    """The manifest cannot be turned into a prompt the model was trained on."""


def dialect_for(manifest: Manifest):
    """The dialect this manifest names, or the default."""
    from .dialects import get

    return get(manifest.model.dialect)


def describe_perturbation(manifest: Manifest) -> str:
    """The perturbation line, as the manifest's dialect states it."""
    dialect = dialect_for(manifest)
    describe = getattr(dialect, "describe_perturbation", None)
    if describe is not None:
        return describe(manifest)
    return manifest.perturbation.description


def build_prompt(manifest: Manifest, *, wrap_turns: bool = True) -> str:
    """Render the manifest as the model's input string.

    Set ``wrap_turns=False`` for a backend that applies the chat template
    itself, such as an OpenAI-compatible chat endpoint.
    """
    return dialect_for(manifest).render(manifest, wrap=wrap_turns)
