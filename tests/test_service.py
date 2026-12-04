"""The service boundary: the result shape a calling agent depends on, pinned.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from cell_lab import (
    Hypothesis,
    Screen,
    StoppingPolicy,
    evaluate,
    probe,
    reproduce,
    validate,
)
from cell_lab.runners.fake import FakeRunner

from test_core import (
    DOWN,
    FILLER,
    UP,
    cli_env,
    flat_runner,
    make_manifest,
    reversing_runner,
)

def test_the_agent_cannot_move_the_stopping_rule_without_changing_the_hash():
    loose = make_manifest(stopping=StoppingPolicy(block_size=2, max_runs=8))
    tight = make_manifest(
        stopping=StoppingPolicy(block_size=2, max_runs=8, overlap_precision=0.2)
    )
    assert loose.sha256() != tight.sha256()


def test_stopping_policy_rejects_a_budget_smaller_than_a_block():
    with pytest.raises(Exception):
        StoppingPolicy(block_size=8, max_runs=4)


def test_the_agreement_carries_the_rule_it_was_judged_by():
    result = evaluate(make_manifest(), reversing_runner())
    judged = result.to_dict()["agreement"]["judged_by"]
    policy = make_manifest().stopping
    assert judged["overlap_min"] == policy.overlap_min
    assert judged["overlap_precision"] == policy.overlap_precision
    assert judged["top_k"] == policy.top_k


def test_evaluate_returns_a_complete_json_serializable_result():
    result = evaluate(make_manifest(), reversing_runner())
    payload = result.to_dict()

    json.dumps(payload)
    assert payload["schema"] == "cellgemma-agent-lab/result/3"
    assert payload["reproducible"] is True
    assert payload["manifest_sha256"] == make_manifest().sha256()
    assert payload["n_runs"] >= 4
    assert payload["outcome"] == "consistent"
    assert payload["agreement"]["settled"] is True
    assert payload["agreement"]["half_width"] <= 0.05
    assert len(payload["agreement"]["interval"]) == 2
    assert payload["agreement"]["gene_set"]["id"].startswith("GENESET:")
    assert payload["experimental_scoring"] is None
    assert payload["against_declared_hypothesis"] == "undecided"
    assert len(payload["per_run"]) == payload["n_runs"]
    assert "reversal_score" not in payload["per_run"][0]


def test_experimental_scoring_is_reported_and_decides_nothing():
    plain = evaluate(make_manifest(), reversing_runner())
    scored = evaluate(make_manifest(), reversing_runner(), experimental_scoring=True)

    assert scored.outcome == plain.outcome
    assert scored.n_runs == plain.n_runs
    assert scored.claims[0]["object"] == plain.claims[0]["object"]
    payload = scored.to_dict()
    assert payload["experimental_scoring"]["median"] > 0
    assert payload["against_declared_hypothesis"] == "supported"
    assert "reversal_score" in payload["per_run"][0]
    assert any(w.startswith("experimental scoring") for w in scored.warnings)


class DispatchRunner:
    """Behaves differently for the lead and for the control.

    A real backend sees two different prompts for a lead and its control. The
    plain fake ignores the prompt, so a control test needs a runner that does
    not.
    """

    name = "dispatch"

    def __init__(self, marker: str, on_match, otherwise):
        self.marker, self.on_match, self.otherwise = marker, on_match, otherwise

    def generate(self, prompt, **kwargs):
        chosen = self.on_match if self.marker in prompt else self.otherwise
        return chosen.generate(prompt, **kwargs)

    def describe(self):
        return {"backend": "dispatch"}


def test_evaluate_reports_the_control_alongside_the_result():
    from cell_lab import Perturbation

    control = make_manifest(
        perturbation=Perturbation(
            kind="small_molecule", description="Compound inert", smiles="CC"
        ),
        hypothesis=Hypothesis(
            statement="an unrelated drug does nothing here",
            refutation="it moves the signature",
            expected_direction="none",
        ),
    )
    runner = DispatchRunner("Compound inert", flat_runner(), reversing_runner())

    result = evaluate(make_manifest(), runner, control=control)
    assert result.outcome == "consistent"
    assert result.control is not None
    assert result.control["n_runs"] > 0
    assert result.control["outcome"] == "inconsistent"
    assert result.control["overlap"] < result.agreement.overlap
    assert 0.0 <= result.control["gene_set_jaccard_with_lead"] < 0.5
    assert result.control["cross_overlap"] < result.agreement.overlap
    assert result.control["experimental_scoring"] is None

    scored = evaluate(
        make_manifest(), runner, control=control, experimental_scoring=True
    )
    assert scored.spread.median > scored.control["experimental_scoring"]["median"]


def test_cross_arm_overlap_is_reported_for_every_control():
    from cell_lab import Perturbation

    control = make_manifest(
        perturbation=Perturbation(
            kind="small_molecule", description="Compound inert", smiles="CC"
        ),
        hypothesis=Hypothesis(
            statement="a different compound gives a different answer",
            refutation="the arms are indistinguishable",
            expected_direction="none",
        ),
    )
    runner = DispatchRunner("Compound inert", flat_runner(), reversing_runner())
    summary = evaluate(make_manifest(), runner, control=control).control

    assert summary["cross_overlap"] is not None
    assert summary["varies_perturbation"] is True
    assert "perturbation.smiles" in summary["varies"]
    assert summary["cross_vs_within_ratio"] is not None
    assert summary["arms_indistinguishable"] is False


def test_a_model_ignoring_the_perturbation_is_caught_with_no_ground_truth():
    """Both arms get the same runner, so neither responds to the compound.

    Cross-arm J then matches each arm's own J, which is the signature of
    overlap measuring prompt stability rather than a response. No external
    data, no labels, no signature needed.
    """
    from cell_lab import Perturbation

    control = make_manifest(
        perturbation=Perturbation(
            kind="small_molecule", description="Compound inert", smiles="CC"
        ),
        hypothesis=Hypothesis(
            statement="a different compound gives a different answer",
            refutation="the arms are indistinguishable",
            expected_direction="none",
        ),
    )
    result = evaluate(make_manifest(), reversing_runner(), control=control)
    summary = result.control

    assert summary["varies_perturbation"] is True
    assert summary["arms_indistinguishable"] is True
    assert summary["cross_vs_within_ratio"] == pytest.approx(1.0, abs=0.1)
    assert any("prompt stability" in w for w in result.warnings)


def test_a_control_that_does_not_vary_the_perturbation_says_so():
    from cell_lab import CellContext

    control = make_manifest(
        cell_context=CellContext(name="other", source_genes=("ZZZ", "YYY")),
        hypothesis=Hypothesis(
            statement="an unrelated context",
            refutation="it matches",
            expected_direction="none",
        ),
    )
    result = evaluate(make_manifest(), reversing_runner(), control=control)
    assert result.control["varies_perturbation"] is False
    assert any("does not vary the perturbation" in w for w in result.warnings)


def test_an_agreement_hypothesis_is_judged_with_no_scoring_requested():
    declared = make_manifest(
        hypothesis=Hypothesis(
            statement="the model answers repeatably here",
            refutation="J settles below 0.5",
            min_overlap=0.5,
        )
    )
    payload = evaluate(declared, reversing_runner()).to_dict()

    assert payload["experimental_scoring"] is None
    assert payload["against_declared_hypothesis"] == "supported"
    assert payload["hypothesis_check"]["parts"][0]["part"] == "min_overlap"


def test_validate_warns_when_the_declaration_cannot_be_checked_by_default():
    bare = make_manifest(
        hypothesis=Hypothesis(
            statement="metformin reverses it",
            refutation="the score misses the threshold",
            threshold=0.2,
        )
    )
    report = validate(bare)
    assert report["declares"]["checkable_by_default"] is False
    assert any("nothing it declares will be checked" in a for a in report["advisories"])

    declared = make_manifest(
        hypothesis=Hypothesis(
            statement="the model answers repeatably",
            refutation="J settles below 0.5",
            min_overlap=0.5,
        )
    )
    assert validate(declared)["declares"]["checkable_by_default"] is True


def test_validate_warns_when_top_k_is_close_to_the_emitted_list_length():
    from cell_lab import DecodingSpec

    tight = make_manifest(decoding=DecodingSpec(max_new_tokens=128))
    assert any("J rises with k" in a for a in validate(tight)["advisories"])


def test_an_inflated_top_k_is_warned_about_in_the_result():
    narrow = make_manifest(stopping=StoppingPolicy(block_size=4, max_runs=8, top_k=400))
    result = evaluate(narrow, reversing_runner())
    assert any("inflated toward 1.0" in w for w in result.warnings)


def test_an_unconvincing_result_is_reported_not_raised():
    result = evaluate(make_manifest(), reversing_runner(jitter=4.0))
    assert result.outcome == "inconsistent"
    assert any("disagree" in w for w in result.warnings)


def test_warnings_name_the_things_that_argue_against_the_headline():
    class Babbler:
        name = "babbler"

        def generate(self, prompt, *, seed, temperature, max_new_tokens):
            from cell_lab.runners.base import Completion

            return Completion(text="no genes here", seed=seed)

        def describe(self):
            return {}

    result = evaluate(make_manifest(), Babbler())
    assert result.n_runs == 0
    assert any("failed to parse" in w for w in result.warnings)


def test_evaluate_writes_a_record_when_asked(tmp_path):
    result = evaluate(make_manifest(), reversing_runner(), record_dir=tmp_path)
    root = Path(result.record_path)
    assert root.is_dir()
    assert (root / "manifest.json").exists()
    record = json.loads((root / "record.json").read_text())
    assert record["reproducible"] is True


def test_probe_runs_with_no_manifest_at_all():
    result = probe("anything at all", reversing_runner(), n=2)
    assert result.n_runs == 2
    assert result.reproducible is False
    assert result.outcome == "exhausted"
    assert result.spread is None
    assert result.agreement is not None
    assert result.against_declared_hypothesis == "undeclared"


def test_probe_says_plainly_that_it_is_not_citable():
    result = probe("anything", reversing_runner(), n=1)
    assert any("not citable" in w for w in result.warnings)


def test_a_screen_without_a_signature_is_judged_on_overlap_alone():
    from cell_lab import run_until_settled

    screen = Screen.ad_hoc(
        "bare prompt", stopping=StoppingPolicy(block_size=2, max_runs=4)
    )
    runset = run_until_settled(reversing_runner(), screen)
    assert not runset.screen.is_scored
    assert runset.outcome in {"consistent", "inconsistent", "exhausted"}
    assert runset.agreement is not None


def test_an_exploratory_record_is_marked_as_such(tmp_path):
    from cell_lab import run_until_settled, write_record

    screen = Screen.ad_hoc(
        "bare prompt", stopping=StoppingPolicy(block_size=2, max_runs=2)
    )
    runset = run_until_settled(reversing_runner(), screen)
    root = write_record(runset, tmp_path)

    record = json.loads((root / "record.json").read_text())
    assert record["reproducible"] is False
    assert record["hypothesis"] is None
    assert not (root / "manifest.json").exists()
    assert "Exploratory run" in (root / "README.md").read_text()


def test_reproduce_reruns_a_record_and_compares(tmp_path):
    first = evaluate(make_manifest(), reversing_runner(), record_dir=tmp_path)
    again = reproduce(first.record_path, reversing_runner())

    assert again["manifest_sha256"] == make_manifest().sha256()
    assert again["fresh_outcome"] == again["original_outcome"]
    assert again["overlap_delta"] == pytest.approx(0.0, abs=1e-9)
    assert again["gene_set_jaccard"] == pytest.approx(1.0)
    assert again["median_delta"] is None


def test_reproduce_compares_r_only_when_both_sides_scored_it(tmp_path):
    first = evaluate(
        make_manifest(),
        reversing_runner(),
        record_dir=tmp_path,
        experimental_scoring=True,
    )
    again = reproduce(first.record_path, reversing_runner(), experimental_scoring=True)
    assert again["median_delta"] == pytest.approx(0.0, abs=1e-9)
    assert "tolerance band" in again["note"]


def test_validate_costs_no_gpu_time_and_echoes_the_declaration():
    report = validate(make_manifest())
    assert report["ok"] is True
    assert report["refutation"]
    assert report["prompt_characters"] > 0


def _cli(*args: str) -> tuple[int, dict]:
    proc = subprocess.run(
        [sys.executable, "-m", "cell_lab.cli", *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=cli_env(),
    )
    return proc.returncode, json.loads(proc.stdout)


def test_cli_evaluate_writes_only_json_to_stdout(tmp_path):
    manifest = make_manifest()
    path = tmp_path / "m.json"
    manifest.save(path)

    code, payload = _cli("evaluate", str(path), "--backend", "fake")
    assert code == 0
    assert payload["schema"] == "cellgemma-agent-lab/result/3"
    assert payload["manifest_sha256"] == manifest.sha256()
    assert payload["experimental_scoring"] is None

    code, payload = _cli(
        "evaluate", str(path), "--backend", "fake", "--experimental-scoring"
    )
    assert code == 0
    assert payload["experimental_scoring"]["scored_with"]["ramp"] == "linear"


def test_cli_reports_a_bad_manifest_as_json_with_exit_2(tmp_path):
    path = tmp_path / "broken.json"
    path.write_text(json.dumps({"schema": "cellgemma-agent-lab/manifest/99"}))

    code, payload = _cli("validate", str(path))
    assert code == 2
    assert payload["ok"] is False
    assert payload["error"] == "manifest"
