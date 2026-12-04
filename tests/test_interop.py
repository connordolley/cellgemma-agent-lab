"""What a harness other than Claude Code depends on: the published contract,
typed claims, and progress it can read as data.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


import pytest

from cell_lab import evaluate, probe
from cell_lab.provenance import PREDICATES, result_sha256
from cell_lab.schemas import ALL as SCHEMAS

from test_core import (
    DOWN,
    FILLER,
    UP,
    cli_env,
    flat_runner,
    make_manifest,
    reversing_runner,
)
from cell_lab.runners.fake import FakeRunner

def test_the_python_api_needs_no_cli_and_no_files():
    result = evaluate(make_manifest(), reversing_runner())
    assert result.n_runs > 0
    assert result.record_path == ""
    json.dumps(result.to_dict())


def test_every_evaluation_emits_exactly_one_claim():
    for runner in (reversing_runner(), flat_runner(), reversing_runner(jitter=4.0)):
        result = evaluate(make_manifest(), runner)
        assert len(result.claims) == 1


def test_an_inconsistent_result_still_emits_a_claim():
    """A graph that stores only the tidy results is a biased record of what was tried."""
    result = evaluate(make_manifest(), flat_runner())
    claim = result.claims[0]
    assert claim["outcome"] == "inconsistent"
    assert claim["n"] > 0
    assert claim["overlap"] < make_manifest().stopping.overlap_min


def test_a_claim_states_model_revision_gene_set_perturbation_context_overlap_hash():
    manifest = make_manifest()
    result = evaluate(manifest, reversing_runner())
    claim = result.claims[0]

    assert claim["model"] == manifest.model.repo
    assert claim["model_revision"] == manifest.model.revision
    assert claim["subject"] == "SMILES:CCO"
    assert claim["context"] == manifest.cell_context.name
    assert claim["object"] == claim["gene_set"]["id"]
    assert claim["object"] == result.agreement.gene_set.id
    assert claim["overlap"] == pytest.approx(result.agreement.overlap, abs=1e-4)
    assert claim["manifest_sha256"] == manifest.sha256()
    assert claim["outcome"] == result.outcome


def test_a_claim_carries_no_score_disease_or_confidence_grade():
    claim = evaluate(
        make_manifest(), reversing_runner(), experimental_scoring=True
    ).claims[0]
    for absent in ("value", "spread", "confidence", "object_label"):
        assert absent not in claim
    assert not any(c.startswith("experimental scoring") for c in claim["caveats"])


def test_no_predicate_asserts_treatment():
    for name, meaning in PREDICATES.items():
        assert "predicted" in name
        assert "treat" not in name and "revers" not in name
        assert meaning.strip()


def test_a_claim_carries_its_evidence_and_the_prior_declaration():
    manifest = make_manifest()
    result = evaluate(manifest, reversing_runner())
    evidence = result.claims[0]["evidence"]

    assert evidence["manifest_sha256"] == manifest.sha256()
    assert evidence["tool"].startswith("cellgemma-agent-lab/")
    assert evidence["hypothesis_declared_before_running"]
    assert evidence["result_matched_declaration"] in {
        "supported",
        "refuted",
        "undecided",
        "undeclared",
    }


def test_caveats_always_include_the_in_silico_framing():
    result = evaluate(make_manifest(), reversing_runner())
    assert any("not medical advice" in c for c in result.claims[0]["caveats"])


def test_quantization_appears_as_a_caveat():
    from cell_lab import RunnerSpec

    manifest = make_manifest(runner=RunnerSpec(quantization="q4_k_m"))
    result = evaluate(manifest, reversing_runner())
    assert any("quantization" in c for c in result.claims[0]["caveats"])


def test_the_subject_prefers_a_stable_identifier():
    from cell_lab import Perturbation

    manifest = make_manifest(
        perturbation=Perturbation(
            kind="small_molecule",
            description="d",
            smiles="CCO",
            inchikey="LFQSCWFLJHTTHZ-UHFFFAOYSA-N",
        )
    )
    claim = evaluate(manifest, reversing_runner()).claims[0]
    assert claim["subject"].startswith("INCHIKEY:")


def test_a_probe_produces_no_claims():
    assert probe("anything", reversing_runner(), n=1).claims == []


def test_the_result_hash_ignores_timing_so_reingestion_does_not_duplicate():
    a = evaluate(make_manifest(), reversing_runner())
    b = evaluate(make_manifest(), reversing_runner())
    assert result_sha256(a) == result_sha256(b)


def test_the_result_hash_changes_when_the_conclusion_changes():
    a = evaluate(make_manifest(), reversing_runner())
    b = evaluate(make_manifest(), flat_runner())
    assert result_sha256(a) != result_sha256(b)


def test_every_schema_is_valid_json_and_identifies_itself():
    for name, doc in SCHEMAS.items():
        json.dumps(doc)
        assert doc["$id"].startswith("cellgemma-agent-lab/")
        assert doc["title"]


def test_a_real_result_satisfies_the_required_fields_of_its_schema():
    payload = evaluate(make_manifest(), reversing_runner()).to_dict()
    for field in SCHEMAS["result"]["required"]:
        assert field in payload, field
    assert payload["outcome"] in SCHEMAS["result"]["properties"]["outcome"]["enum"]


def test_the_result_carries_the_declaration_check_for_a_consumer():
    result = evaluate(make_manifest(), reversing_runner()).to_dict()
    assert "hypothesis_check" in result
    assert result["hypothesis_check"]["verdict"] == result["against_declared_hypothesis"]


def test_a_real_claim_satisfies_the_required_fields_of_its_schema():
    claim = evaluate(make_manifest(), reversing_runner()).claims[0]
    for field in SCHEMAS["claim"]["required"]:
        assert field in claim, field
    assert claim["predicate"] in SCHEMAS["claim"]["properties"]["predicate"]["enum"]
    assert claim["outcome"] in SCHEMAS["claim"]["properties"]["outcome"]["enum"]


def _run(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "cell_lab.cli", *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=cli_env(),
    )


def test_schema_verb_prints_the_contracts():
    proc = _run("schema", "claim")
    assert proc.returncode == 0
    assert json.loads(proc.stdout)["$id"] == "cellgemma-agent-lab/claim/2"


def test_progress_jsonl_is_parseable_and_never_touches_stdout(tmp_path):
    path = tmp_path / "m.json"
    make_manifest().save(path)

    proc = _run(
        "evaluate", str(path), "--backend", "fake", "--progress", "jsonl"
    )
    assert proc.returncode == 0

    events = [json.loads(line) for line in proc.stderr.splitlines() if line.strip()]
    assert {e["event"] for e in events} >= {"started", "block", "finished"}
    assert all(e["schema"] == "cellgemma-agent-lab/progress/1" for e in events)

    assert json.loads(proc.stdout)["schema"] == "cellgemma-agent-lab/result/3"
    blocks = [e for e in events if e["event"] == "block"]
    assert all("overlap" in e for e in blocks)


def test_progress_can_be_silenced_entirely(tmp_path):
    path = tmp_path / "m.json"
    make_manifest().save(path)

    proc = _run("evaluate", str(path), "--backend", "fake", "--progress", "none")
    assert proc.stderr.strip() == ""
    assert json.loads(proc.stdout)["n_runs"] > 0


def test_the_record_on_disk_is_self_contained(tmp_path):
    result = evaluate(make_manifest(), reversing_runner(), record_dir=tmp_path)
    record = json.loads((Path(result.record_path) / "record.json").read_text())

    assert record["manifest"] is not None
    assert record["manifest_sha256"] == make_manifest().sha256()
    assert len(record["runs"]) == result.n_runs
    assert record["claims"] == result.claims
    assert len(record["claims"]) == 1
