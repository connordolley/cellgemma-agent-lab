"""The dialect seam: nothing outside cell_lab.dialects knows what a prompt looks
like, and decoupling the format did not cost reproducibility.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from typing import Any

import pytest

from cell_lab import dialects
from cell_lab.dialects import CellGemmaDialect, SignedJSONDialect, spec_sha256
from cell_lab.manifest import ManifestError
from cell_lab.parse import ParseError, Prediction
from cell_lab.prompt import PromptError, build_prompt
from cell_lab.screen import Screen
from cell_lab.service import evaluate, reproduce
from cell_lab.runners.base import Completion
from cell_lab.scaffold import scaffold


def _manifest(**kwargs):
    manifest, _ = scaffold(
        perturbation="metformin", smiles="C", smoke=True, **kwargs
    )
    return manifest


def test_the_default_dialect_is_cellgemma():
    assert dialects.DEFAULT == "cellgemma-e4b/1"
    assert dialects.get().id == dialects.DEFAULT
    assert dialects.get("").id == dialects.DEFAULT


def test_an_unknown_dialect_is_a_structured_manifest_error():
    with pytest.raises(ManifestError) as caught:
        dialects.get("gpt-cells/9")
    assert caught.value.path == "model.dialect"
    assert "cellgemma-e4b/1" in caught.value.expected


def test_registering_over_an_existing_id_is_refused():
    with pytest.raises(ValueError, match="already registered"):
        dialects.register(CellGemmaDialect())


def test_a_new_model_needs_no_change_to_the_package():
    @dataclass(frozen=True)
    class ToyDialect:
        id: str = "toy/1"
        description: str = "a model that answers with bare gene names, up only"
        requires_preamble: bool = False
        stop_tokens: tuple[str, ...] = ()
        add_special_tokens: bool = True

        def render(self, manifest, *, wrap=True):
            return "GENES? " + " ".join(manifest.cell_context.source_genes[:5])

        def parse(self, text, *, vocabulary=None, min_genes=1):
            genes = tuple(t.upper() for t in text.split())
            if len(genes) < min_genes:
                raise ParseError("nothing to rank")
            return Prediction(genes=genes, signs=(1,) * len(genes))

        def spec(self) -> dict[str, Any]:
            return {"id": self.id, "output": "bare gene names"}

    try:
        dialects.register(ToyDialect())
        manifest = _manifest()
        manifest = replace(
            manifest, model=replace(manifest.model, dialect="toy/1")
        )

        prompt = build_prompt(manifest)
        assert prompt.startswith("GENES? ")
        assert "<|turn>" not in prompt

        runner = _FixedRunner("ACTB GAPDH COL1A1")
        result = evaluate(manifest, runner)
        assert result.dialect["id"] == "toy/1"
        assert result.n_runs > 0
        assert not result.parse_failures
    finally:
        dialects._REGISTRY.pop("toy/1", None)


class _FixedRunner:
    """A runner that returns one fixed string, whatever the prompt."""

    name = "fixed"

    def __init__(self, text: str) -> None:
        self.text = text
        self.prompts: list[str] = []

    def generate(self, prompt, *, seed, temperature, max_new_tokens):
        self.prompts.append(prompt)
        return Completion(text=self.text, seed=seed, backend=self.name)

    def describe(self):
        return {"backend": self.name}


def test_cellgemma_renders_the_trained_sections_and_the_gemma4_wrapper():
    text = build_prompt(_manifest())
    assert text.startswith("<|turn>user\n")
    assert text.endswith("\n<|turn>model\n")
    assert "<start_of_turn>" not in text
    assert text.index("Source:") < text.index("Mean Global prediction:")
    assert text.index("Mean Global prediction:") < text.index("Target:")


def test_cellgemma_refuses_to_render_without_a_preamble():
    manifest, _ = scaffold(perturbation="metformin", smiles="C")
    with pytest.raises(PromptError) as caught:
        build_prompt(manifest)
    assert caught.value.path == "preamble"
    assert caught.value.fix


def test_a_manifest_may_override_the_wrapper_and_that_changes_its_identity():
    manifest = _manifest()
    assert manifest.model.turn_prefix == ""

    pinned = replace(
        manifest,
        model=replace(manifest.model, turn_prefix="A:", turn_suffix="B:"),
    )
    assert build_prompt(pinned).startswith("A:")
    assert build_prompt(pinned).endswith("B:")
    assert pinned.run_set_id != manifest.run_set_id


def test_naming_a_different_dialect_changes_the_manifest_hash():
    manifest = _manifest()
    other = replace(
        manifest, model=replace(manifest.model, dialect="signed-json/1")
    )
    assert other.run_set_id != manifest.run_set_id


def test_signed_json_renders_json_and_needs_no_preamble():
    manifest, attention = scaffold(perturbation="metformin", smiles="C")
    manifest = replace(
        manifest, model=replace(manifest.model, dialect="signed-json/1")
    )
    body = json.loads(build_prompt(manifest))
    assert body["task"] == "perturbation_response"
    assert body["perturbation"]["smiles"] == "C"
    assert body["cell_context"]["expressed_genes"]
    assert "instructions" not in body


def test_signed_json_ranks_by_magnitude_when_given_magnitudes():
    dialect = SignedJSONDialect()
    parsed = dialect.parse(
        json.dumps({"genes": {"AAA": 0.2, "BBB": -2.5, "CCC": 1.1}})
    )
    assert parsed.genes == ("BBB", "CCC", "AAA")
    assert parsed.signs == (-1, 1, 1)
    assert parsed.weights == (-2.5, 1.1, 0.2)
    ranking = parsed.signed_ranking()
    assert [gene for gene, _ in ranking] == ["CCC", "AAA", "BBB"]


def test_signed_json_falls_back_to_order_without_magnitudes():
    parsed = SignedJSONDialect().parse(
        json.dumps({"up": ["AAA", "BBB"], "down": ["CCC"]})
    )
    assert parsed.genes == ("AAA", "BBB", "CCC")
    assert parsed.signs == (1, 1, -1)
    assert parsed.weights == ()


def test_signed_json_rejects_output_it_cannot_rank():
    dialect = SignedJSONDialect()
    with pytest.raises(ParseError, match="not JSON"):
        dialect.parse("+AAA -BBB")
    with pytest.raises(ParseError, match="neither"):
        dialect.parse(json.dumps({"summary": "the drug works"}))


def test_two_dialects_read_the_same_reply_differently():
    reply = json.dumps({"up": ["AAA"], "down": ["BBB"]})
    assert SignedJSONDialect().parse(reply).genes == ("AAA", "BBB")
    with pytest.raises(ParseError):
        CellGemmaDialect().parse(reply, min_genes=2)


def test_a_record_stores_which_dialect_formatted_it(tmp_path):
    manifest = _manifest()
    evaluate(manifest, _FixedRunner("+AAA -BBB +CCC"), record_dir=tmp_path)
    record = json.loads(
        (tmp_path / manifest.run_set_id / "record.json").read_text()
    )
    assert record["dialect"]["id"] == "cellgemma-e4b/1"
    assert record["dialect"]["spec_sha256"] == spec_sha256(CellGemmaDialect())


def test_reproduce_notices_an_implementation_edited_without_a_version_bump(
    tmp_path, monkeypatch
):
    manifest = _manifest()
    evaluate(manifest, _FixedRunner("+AAA -BBB +CCC"), record_dir=tmp_path)
    record_dir = tmp_path / manifest.run_set_id

    edited = CellGemmaDialect(source_label="Baseline:")
    assert edited.id == "cellgemma-e4b/1"
    monkeypatch.setitem(dialects._REGISTRY, edited.id, edited)

    report = reproduce(record_dir, _FixedRunner("+AAA -BBB +CCC"))
    assert report["comparable"] is False
    assert report["dialect_drift"]["kind"] == "same_id_different_spec"


def test_reproduce_reports_comparable_when_the_format_is_unchanged(tmp_path):
    manifest = _manifest()
    evaluate(manifest, _FixedRunner("+AAA -BBB +CCC"), record_dir=tmp_path)
    report = reproduce(
        tmp_path / manifest.run_set_id, _FixedRunner("+AAA -BBB +CCC")
    )
    assert report["comparable"] is True
    assert report["dialect_drift"] is None


def test_nothing_outside_dialects_mentions_a_prompt_section_or_turn_marker():
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent / "src" / "cell_lab"
    offenders = []
    for path in root.rglob("*.py"):
        if "dialects" in path.parts:
            continue
        text = path.read_text(encoding="utf-8")
        for needle in ("<|turn>", "Mean Global prediction:", "Target:"):
            for line in text.splitlines():
                stripped = line.strip()
                if needle in line and not (
                    stripped.startswith("#")
                    or stripped.startswith('"')
                    or stripped.startswith("*")
                    or stripped.startswith("``")
                ):
                    offenders.append(f"{path.name}: {stripped[:70]}")
    assert not offenders, offenders


def test_an_ad_hoc_screen_can_name_a_dialect_too():
    screen = Screen.ad_hoc("{}", dialect_id="signed-json/1")
    assert screen.dialect.id == "signed-json/1"
    assert Screen.ad_hoc("x").dialect.id == dialects.DEFAULT
