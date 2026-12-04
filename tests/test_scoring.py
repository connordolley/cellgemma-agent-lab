"""The scoring block: every parameter that moves R is in the manifest and its hash."""

from __future__ import annotations

import json
from dataclasses import fields, replace
from pathlib import Path

import pytest

from cell_lab import ManifestError, ModelSpec, ScoringSpec, evaluate, presets
from cell_lab.parse import parse_prediction
from cell_lab.score import reversal_score

from test_core import DOWN, UP, make_manifest
from test_service import reversing_runner

RAW = json.loads(
    (Path(__file__).parent / "fixtures" / "cellgemma_e4b_real_output.json").read_text(
        encoding="utf-8"
    )
)["raw_response"]


def test_every_scoring_parameter_is_in_the_hash():
    base = make_manifest()
    assert base.to_dict()["scoring"] == {"weight": 1.0, "ramp": "linear", "half_life": 0.0}
    for scoring in (
        ScoringSpec(weight=0.0),
        ScoringSpec(ramp="exponential", half_life=0.25),
        ScoringSpec(ramp="exponential", half_life=0.10),
    ):
        assert replace(base, scoring=scoring).sha256() != base.sha256()


def test_the_scoring_block_round_trips(tmp_path):
    manifest = replace(
        make_manifest(), scoring=ScoringSpec(weight=0.5, ramp="exponential", half_life=0.2)
    )
    path = manifest.save(tmp_path / "m.json")
    loaded = type(manifest).load(path)
    assert loaded.scoring == manifest.scoring
    assert loaded.sha256() == manifest.sha256()


@pytest.mark.parametrize(
    "kwargs, path",
    [
        ({"weight": -1.0}, "scoring.weight"),
        ({"ramp": "sigmoid"}, "scoring.ramp"),
        ({"ramp": "exponential"}, "scoring.half_life"),
        ({"ramp": "linear", "half_life": 0.25}, "scoring.half_life"),
    ],
)
def test_a_scoring_block_that_cannot_mean_what_it_says_is_refused(kwargs, path):
    with pytest.raises(ManifestError) as caught:
        ScoringSpec(**kwargs)
    assert caught.value.path == path


def test_the_decoder_fields_are_gone():
    """Nothing ran a decoder, so a pinned decoder sha could only mislead."""
    names = {f.name for f in fields(ModelSpec)}
    assert "decoder" not in names and "decoder_sha256" not in names


def test_both_ramps_give_the_same_order():
    prediction = parse_prediction(RAW)
    linear = [g for g, _ in prediction.signed_ranking(ramp="linear")]
    exponential = [
        g for g, _ in prediction.signed_ranking(ramp="exponential", half_life=0.25)
    ]
    assert linear == exponential


def test_with_weight_zero_the_ramp_cannot_matter():
    """Unweighted KS reads only the order, and both ramps give the same order."""
    prediction = parse_prediction(RAW)
    up, down = prediction.genes[1:40:3], prediction.genes[2:60:5]
    a = reversal_score(prediction, up, down, scoring=ScoringSpec(weight=0.0))
    b = reversal_score(
        prediction,
        up,
        down,
        scoring=ScoringSpec(weight=0.0, ramp="exponential", half_life=0.1),
    )
    assert a == b


def test_the_weight_exponent_can_move_r_on_real_output():
    """The reason it has to be hashed: same output, same signature, opposite R."""
    prediction = parse_prediction(RAW)
    up = ("ADGRL4", "GANAB", "TRAF1", "WASF2")
    down = ("MSTO1", "DUSP10", "PHLDA1", "LPXN")
    w0 = reversal_score(prediction, up, down, scoring=ScoringSpec(weight=0.0))
    w1 = reversal_score(prediction, up, down, scoring=ScoringSpec(weight=1.0))
    assert w0 == pytest.approx(-0.3387, abs=1e-4)
    assert w1 == pytest.approx(0.3101, abs=1e-4)


def test_published_fixture_numbers():
    """The values quoted in docs/scoring-sensitivity.md."""
    prediction = parse_prediction(RAW)
    expected = {"toy-fibrotic": -0.357143, "toy-inflammatory": 0.397541}
    configs = [
        ScoringSpec(weight=0.0),
        ScoringSpec(weight=1.0),
        ScoringSpec(weight=0.0, ramp="exponential", half_life=0.25),
        ScoringSpec(weight=1.0, ramp="exponential", half_life=0.25),
    ]
    for name, value in expected.items():
        sig = presets.disease_signature(name)
        for scoring in configs:
            r = reversal_score(prediction, sig.up, sig.down, scoring=scoring)
            assert r == pytest.approx(value, abs=1e-6), (name, scoring)


def test_the_result_says_how_it_was_scored_and_per_run_agrees():
    scoring = ScoringSpec(weight=0.0, ramp="exponential", half_life=0.25)
    manifest = replace(make_manifest(), scoring=scoring)
    payload = evaluate(
        manifest, reversing_runner(), experimental_scoring=True
    ).to_dict()

    assert payload["experimental_scoring"]["scored_with"] == {
        "weight": 0.0,
        "ramp": "exponential",
        "half_life": 0.25,
    }
    per_run = sorted(row["reversal_score"] for row in payload["per_run"])
    assert per_run[0] == pytest.approx(payload["experimental_scoring"]["low"])
    assert per_run[-1] == pytest.approx(payload["experimental_scoring"]["high"])


def test_scoring_is_off_unless_asked_for():
    payload = evaluate(make_manifest(), reversing_runner()).to_dict()
    assert payload["experimental_scoring"] is None
    assert all("reversal_score" not in row for row in payload["per_run"])


def test_a_bare_call_matches_the_manifest_default():
    prediction = parse_prediction("+EEE -AAA +FFF -BBB +G001 -G002")
    assert reversal_score(prediction, UP, DOWN) == reversal_score(
        prediction, UP, DOWN, scoring=make_manifest().scoring
    )
