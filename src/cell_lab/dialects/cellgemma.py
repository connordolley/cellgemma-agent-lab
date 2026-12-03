"""The CellGemma dialect: the trained prompt template and ``+GENE``/``-GENE`` output.

Renders the preamble, the perturbation, ``Source:``, ``Mean Global prediction:``
and ``Target:`` inside the Gemma 4 ``<|turn>`` wrapper. The preamble is not
invented here; it comes from the manifest, and rendering without one raises.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..manifest import Manifest
from ..parse import Prediction, parse_prediction

TURN_PREFIX = "<|turn>user\n"
TURN_SUFFIX = "\n<|turn>model\n"

@dataclass(frozen=True)
class CellGemmaDialect:
    """CellGemma's own input and output format."""

    id: str = "cellgemma-e4b/1"
    description: str = (
        "google/cellgemma-e4b: Gemma 4 turn wrapper, Source/Mean Global "
        "prediction/Target sections, ranked +GENE/-GENE output."
    )
    requires_preamble: bool = True
    stop_tokens: tuple[str, ...] = ("<|turn>",)
    add_special_tokens: bool = False
    turn_prefix: str = TURN_PREFIX
    turn_suffix: str = TURN_SUFFIX
    source_label: str = "Source:"
    mean_shift_label: str = "Mean Global prediction:"
    target_label: str = "Target:"
    #: How many baseline genes the template carries. 0 means all of them.
    max_source_genes: int = 0

    def describe_perturbation(self, manifest: Manifest) -> str:
        """The perturbation line, as the manifest states it.

        Taken from the manifest rather than composed here, so that what the
        model saw is literally what the record shows.
        """
        p = manifest.perturbation
        if p.description:
            return p.description
        if p.kind == "small_molecule":
            return f"Compound {p.smiles}"
        return f"{p.kind}: {', '.join(p.genes)}"

    def render(self, manifest: Manifest, *, wrap: bool = True) -> str:
        from ..prompt import PromptError as _PromptError

        if self.requires_preamble and not manifest.preamble.strip():
            raise _PromptError(
                "manifest.preamble is empty. Copy the preamble verbatim from "
                "the model repo's prompt template; do not paraphrase it, "
                "because the model was fine-tuned on the exact wording.",
                path="preamble",
                expected="the preamble copied verbatim from the model repo",
                fix=(
                    "Pass --preamble-file, or --smoke-test for a labelled "
                    "placeholder that is warned about in every result."
                ),
            )

        ctx = manifest.cell_context
        source = ctx.source_genes
        if self.max_source_genes:
            source = source[: self.max_source_genes]

        body = "\n".join(
            [
                manifest.preamble.strip(),
                "",
                self.describe_perturbation(manifest),
                "",
                f"{self.source_label} " + " ".join(source),
                f"{self.mean_shift_label} " + " ".join(ctx.mean_shift_genes),
                self.target_label,
            ]
        )
        if not wrap:
            return body
        prefix = manifest.model.turn_prefix or self.turn_prefix
        suffix = manifest.model.turn_suffix or self.turn_suffix
        return prefix + body + suffix

    def parse(
        self,
        text: str,
        *,
        vocabulary: frozenset[str] | set[str] | None = None,
        min_genes: int = 1,
    ) -> Prediction:
        return parse_prediction(text, vocabulary=vocabulary, min_genes=min_genes)

    def spec(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "turn_prefix": self.turn_prefix,
            "turn_suffix": self.turn_suffix,
            "source_label": self.source_label,
            "mean_shift_label": self.mean_shift_label,
            "target_label": self.target_label,
            "max_source_genes": self.max_source_genes,
            "stop_tokens": list(self.stop_tokens),
            "add_special_tokens": self.add_special_tokens,
            "requires_preamble": self.requires_preamble,
            "output": "ranked +GENE/-GENE tokens, whitespace separated",
        }


__all__ = ["CellGemmaDialect", "TURN_PREFIX", "TURN_SUFFIX"]
