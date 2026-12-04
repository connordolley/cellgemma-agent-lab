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
from cell_lab.agreement import GeneSet, consensus, mean_pairwise_overlap, measure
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


def test_experimental_spread_reports_width():
    preds = [parse_prediction(" ".join(f"+{g}" for g in UP + FILLER[:10]))] * 4
    spread = summarize(preds, UP, DOWN)
    assert spread.n == 4
    assert spread.iqr == pytest.approx(0.0)


def test_identical_runs_overlap_completely_and_agree_on_their_genes():
    pred = parse_prediction(" ".join(["+AAA", "-BBB", "+CCC"]))
    agreement = measure(
        [pred] * 4, top_k=100, overlap_min=0.4, overlap_tolerance=0.05
    )
    assert agreement.overlap == pytest.approx(1.0)
    assert agreement.gene_set.up == ("AAA", "CCC")
    assert agreement.gene_set.down == ("BBB",)


def test_overlap_is_signed_so_a_flipped_gene_is_a_disagreement():
    a = parse_prediction("+AAA +BBB")
    b = parse_prediction("+AAA -BBB")
    assert mean_pairwise_overlap([a, b]) == pytest.approx(1 / 3)


def test_the_consensus_set_needs_a_strict_majority_of_runs():
    runs = [
        parse_prediction("+AAA +BBB"),
        parse_prediction("+AAA +CCC"),
        parse_prediction("+AAA +BBB"),
        parse_prediction("+AAA -BBB"),
    ]
    # BBB is up in exactly half the runs: not a majority.
    assert consensus(runs).up == ("AAA",)
    assert consensus(runs).down == ()


def test_the_gene_set_id_ignores_order():
    assert GeneSet(up=("A", "B")).id == GeneSet(up=("B", "A")).id
    assert GeneSet(up=("A",)).id != GeneSet(down=("A",)).id


def reversing_runner(jitter: float = 0.05) -> FakeRunner:
    """Moves the signature the reversing way, with fixed-sign leading genes.

    Low jitter gives runs that agree; high jitter shuffles in filler whose
    sign is drawn per seed, so the runs disagree.
    """
    return FakeRunner(
        up_genes=DOWN + FILLER[:60],
        down_genes=UP,
        filler=FILLER[60:],
        jitter=jitter,
        length=48,
    )


def flat_runner() -> FakeRunner:
    """Filler only, every sign drawn per seed: runs that do not agree."""
    return FakeRunner(filler=FILLER, jitter=0.05, length=48)


def test_loop_stops_once_overlap_settles_and_calls_agreeing_runs_consistent():
    runset = run_until_settled(reversing_runner(), make_manifest())
    policy = make_manifest().stopping
    history = runset.agreement.overlap_by_block

    assert runset.outcome == "consistent"
    assert runset.n < policy.max_runs
    assert len(history) >= 2
    assert abs(history[-1] - history[-2]) <= policy.overlap_tolerance
    assert runset.agreement.overlap >= policy.overlap_min


def test_loop_calls_disagreeing_runs_inconsistent_rather_than_sampling_more():
    runset = run_until_settled(reversing_runner(jitter=4.0), make_manifest())
    assert runset.outcome == "inconsistent"
    assert runset.n < make_manifest().stopping.max_runs


def test_loop_reports_exhausted_when_overlap_never_settles():
    manifest = make_manifest(
        stopping=StoppingPolicy(block_size=2, max_runs=8, overlap_tolerance=0.0)
    )
    runset = run_until_settled(reversing_runner(jitter=4.0), manifest)
    assert runset.outcome == "exhausted"
    assert runset.n == 8


def test_no_scoring_parameter_can_move_the_stopping_rule():
    """The point of reading J: the ramp and weight that flip R are not in it."""
    from cell_lab import ScoringSpec

    outcomes = set()
    for scoring in (
        ScoringSpec(),
        ScoringSpec(weight=0.0),
        ScoringSpec(ramp="exponential", half_life=0.1),
    ):
        runset = run_until_settled(reversing_runner(), make_manifest(scoring=scoring))
        outcomes.add((runset.outcome, runset.n, runset.agreement.overlap_by_block))
    assert len(outcomes) == 1


def test_a_screen_with_no_signature_still_settles():
    from cell_lab import Screen

    screen = Screen.ad_hoc(
        "bare prompt", stopping=StoppingPolicy(block_size=2, max_runs=8)
    )
    runset = run_until_settled(reversing_runner(), screen)
    assert runset.outcome == "consistent"
    assert runset.spread is None


def test_every_run_is_kept():
    runset = run_until_settled(reversing_runner(), make_manifest())
    assert len(runset.completions) == runset.n
    assert runset.n >= 4


def _scored(runset):
    s = runset.screen
    runset.spread = summarize(runset.predictions, s.up, s.down, scoring=s.scoring)
    return runset


def test_without_experimental_scoring_the_hypothesis_is_undecided():
    runset = run_until_settled(reversing_runner(), make_manifest())
    assert declared_outcome(runset) == "undecided"


def test_result_is_judged_against_the_hypothesis_declared_up_front():
    runset = _scored(run_until_settled(reversing_runner(), make_manifest()))
    assert declared_outcome(runset) == "supported"

    predicted_nothing = make_manifest(
        hypothesis=Hypothesis(
            statement="testolol does nothing in this context",
            refutation="median reversal score above the control band",
            expected_direction="none",
            threshold=0.2,
        )
    )
    runset = _scored(run_until_settled(reversing_runner(), predicted_nothing))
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
