"""The manifest, the prompt, the parser, the score and the loop."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from dataclasses import replace

from cell_lab import (
    CellContext,
    DecodingSpec,
    DiseaseSignature,
    Hypothesis,
    Lead,
    Manifest,
    ManifestError,
    ParseError,
    Perturbation,
    PromptError,
    StoppingPolicy,
    build_prompt,
    declared_outcome,
    parse_prediction,
    reversal_score,
    run_until_settled,
    summarize,
    write_record,
)
from cell_lab.runners.fake import FakeRunner

UP = ("AAA", "BBB", "CCC", "DDD")
DOWN = ("EEE", "FFF", "GGG", "HHH")
FILLER = tuple(f"G{i:03d}" for i in range(200))

SRC = str(Path(__file__).resolve().parents[1] / "src")


def cli_env() -> dict[str, str]:
    """A minimal environment for running the CLI in a subprocess.

    Deliberately not the caller's environment, so a CELL_LAB_* or HF_TOKEN
    variable on the test machine cannot change the result. Windows cannot
    start Python without SYSTEMROOT, and UTF-8 is pinned so the JSON on stdout
    decodes the same on every platform.
    """
    env = {
        "PYTHONPATH": SRC,
        "PATH": os.environ.get("PATH", ""),
        "PYTHONIOENCODING": "utf-8",
        "PYTHONUTF8": "1",
    }
    for name in ("SYSTEMROOT", "SystemRoot", "WINDIR", "TEMP", "TMP"):
        if name in os.environ:
            env[name] = os.environ[name]
    return env


def make_manifest(**overrides) -> Manifest:
    base = dict(
        lead=Lead(source="manual", drug="testolol", disease="MONDO:0000001"),
        hypothesis=Hypothesis(
            statement="testolol reverses the disease signature in this context",
            refutation="median reversal score at or below the control band",
            threshold=0.2,
        ),
        perturbation=Perturbation(
            kind="small_molecule", description="Compound testolol", smiles="CCO"
        ),
        cell_context=CellContext(name="fibroblast", source_genes=("AAA", "BBB", "EEE")),
        disease_signature=DiseaseSignature(name="sig", up=UP, down=DOWN),
        preamble="PREAMBLE COPIED FROM THE MODEL REPO",
        decoding=DecodingSpec(),
        stopping=StoppingPolicy(block_size=2, max_runs=8),
    )
    base.update(overrides)
    return Manifest(**base)


def test_hypothesis_requires_a_refutation():
    with pytest.raises(ManifestError, match="refutation"):
        Hypothesis(statement="something will happen", refutation="  ")


def test_signature_rejects_a_gene_in_both_directions():
    with pytest.raises(ManifestError, match="both"):
        DiseaseSignature(name="bad", up=("AAA",), down=("AAA",))


def test_small_molecule_needs_a_structure():
    with pytest.raises(ManifestError, match="SMILES"):
        Perturbation(kind="small_molecule", description="mystery drug")


def test_manifest_hash_is_stable_and_order_independent():
    a = make_manifest()
    b = make_manifest()
    assert a.sha256() == b.sha256()
    assert len(a.run_set_id) == 16


def test_manifest_hash_changes_with_quantization():
    from cell_lab import RunnerSpec

    a = make_manifest()
    b = make_manifest(runner=RunnerSpec(quantization="bnb-nf4"))
    assert a.sha256() != b.sha256(), "a 4-bit run must not share an id with bf16"


def test_manifest_round_trips(tmp_path):
    original = make_manifest()
    path = original.save(tmp_path / "m.json")
    assert Manifest.load(path).sha256() == original.sha256()


def test_manifest_refuses_an_unknown_schema(tmp_path):
    data = json.loads(make_manifest().save(tmp_path / "m.json").read_text())
    data["schema"] = "cellgemma-agent-lab/manifest/99"
    with pytest.raises(ManifestError, match="schema"):
        Manifest.from_dict(data)


def test_prompt_refuses_an_empty_preamble():
    with pytest.raises(PromptError, match="preamble"):
        build_prompt(make_manifest(preamble=""))


def test_prompt_has_the_trained_sections_in_order():
    text = build_prompt(make_manifest())
    assert text.index("Source:") < text.index("Mean Global prediction:")
    assert text.index("Mean Global prediction:") < text.index("Target:")
    assert text.index("Target:") < text.rindex("<|turn>model")


def test_prompt_uses_the_turn_wrapper_pinned_by_the_manifest():
    text = build_prompt(make_manifest())
    assert text.startswith("<|turn>user\n")
    assert text.endswith("\n<|turn>model\n")
    assert "<start_of_turn>" not in text

    m = make_manifest()
    other = replace(
        m, model=replace(m.model, turn_prefix="A:", turn_suffix="B:")
    )
    assert build_prompt(other).startswith("A:")
    assert other.run_set_id != m.run_set_id


def test_parses_signs_and_keeps_order():
    p = parse_prediction("+AAA -EEE +BBB")
    assert p.genes == ("AAA", "EEE", "BBB")
    assert p.signs == (1, -1, 1)
    assert p.up == ("AAA", "BBB")
    assert p.down == ("EEE",)


def test_first_mention_of_a_duplicate_wins():
    assert parse_prediction("+AAA -AAA +BBB").genes == ("AAA", "BBB")


def test_out_of_vocabulary_genes_are_reported_not_scored():
    p = parse_prediction("+AAA +ZZZ", vocabulary={"AAA"})
    assert p.genes == ("AAA",)
    assert p.out_of_vocab == ("ZZZ",)


def test_malformed_output_raises_rather_than_scoring_low():
    with pytest.raises(ParseError):
        parse_prediction("the drug appears to downregulate several pathways")


def test_signed_ranking_runs_most_up_to_most_down():
    values = [v for _, v in parse_prediction("+AAA -EEE +BBB").signed_ranking()]
    assert values == sorted(values, reverse=True)


def test_perfect_reversal_scores_positive():
    text = " ".join([f"-{g}" for g in UP] + [f"+{g}" for g in DOWN] + ["+G001"])
    assert reversal_score(parse_prediction(text), UP, DOWN) > 0.5


def test_agreement_with_the_disease_scores_negative():
    text = " ".join([f"+{g}" for g in UP] + [f"-{g}" for g in DOWN] + ["+G001"])
    assert reversal_score(parse_prediction(text), UP, DOWN) < -0.5


def test_unrelated_genes_score_near_zero():
    text = " ".join(f"+{g}" for g in FILLER)
    assert abs(reversal_score(parse_prediction(text), UP, DOWN)) < 1e-9


def test_score_is_symmetric_under_flipping_the_signature():
    text = " ".join([f"-{g}" for g in UP] + [f"+{g}" for g in DOWN] + ["+G001"])
    p = parse_prediction(text)
    assert reversal_score(p, UP, DOWN) == pytest.approx(-reversal_score(p, DOWN, UP))


def test_spread_reports_overlap_and_width():
    preds = [parse_prediction(" ".join(f"+{g}" for g in UP + FILLER[:10]))] * 4
    spread = summarize(preds, UP, DOWN)
    assert spread.n == 4
    assert spread.iqr == pytest.approx(0.0)
    assert spread.gene_overlap == pytest.approx(1.0)


def reversing_runner(jitter: float = 0.05) -> FakeRunner:
    return FakeRunner(
        up_genes=DOWN, down_genes=UP, filler=FILLER, jitter=jitter, length=48
    )


def test_loop_stops_early_once_it_separates_from_the_control():
    control = run_until_settled(
        FakeRunner(filler=FILLER, jitter=0.05, length=48), make_manifest()
    )
    runset = run_until_settled(
        reversing_runner(), make_manifest(), control=control
    )
    assert runset.outcome == "separated"
    assert runset.n < make_manifest().stopping.max_runs


def test_loop_calls_an_unstable_result_unstable_rather_than_sampling_more():
    runset = run_until_settled(reversing_runner(jitter=4.0), make_manifest())
    assert runset.outcome == "unstable"


def test_every_run_is_kept():
    runset = run_until_settled(reversing_runner(), make_manifest())
    assert len(runset.completions) == runset.n
    assert runset.n >= 4


def test_result_is_judged_against_the_hypothesis_declared_up_front():
    runset = run_until_settled(reversing_runner(), make_manifest())
    assert declared_outcome(runset) == "supported"

    predicted_nothing = make_manifest(
        hypothesis=Hypothesis(
            statement="testolol does nothing in this context",
            refutation="median reversal score above the control band",
            expected_direction="none",
            threshold=0.2,
        )
    )
    runset = run_until_settled(reversing_runner(), predicted_nothing)
    assert declared_outcome(runset) == "refuted"


def test_parse_failures_are_recorded_not_swallowed():
    class Babbler:
        name = "babbler"

        def generate(self, prompt, *, seed, temperature, max_new_tokens):
            from cell_lab.runners.base import Completion

            return Completion(text="no genes here at all", seed=seed)

        def describe(self):
            return {}

    runset = run_until_settled(Babbler(), make_manifest())
    assert runset.n == 0
    assert len(runset.parse_failures) == make_manifest().stopping.max_runs


def test_record_is_written_and_names_itself_by_the_manifest_hash(tmp_path):
    manifest = make_manifest()
    runset = run_until_settled(reversing_runner(), manifest)
    root = write_record(runset, tmp_path)

    assert root.name == manifest.run_set_id
    record = json.loads((root / "record.json").read_text())
    assert record["manifest_sha256"] == manifest.sha256()
    assert record["hypothesis"]["refutation"]
    assert len(record["runs"]) == runset.n
    assert len(list((root / "runs").glob("*.txt"))) == runset.n
    assert (root / "README.md").read_text().startswith("# CellLab run set")
