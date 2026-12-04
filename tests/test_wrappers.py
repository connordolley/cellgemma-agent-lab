"""The cold-start helpers: doctor, presets, hash, init, MCP, SKILL.md."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from cell_lab import presets
from cell_lab.doctor import diagnose
from cell_lab.manifest import Manifest, ManifestError
from cell_lab.mcp_server import handle, tool_document
from cell_lab.runners.factory import build_runner
from cell_lab.scaffold import (
    PLACEHOLDER_PREAMBLE,
    control_for,
    file_sha256,
    scaffold,
    summary,
)
from cell_lab.service import evaluate, validate as validate_manifest

ROOT = Path(__file__).resolve().parent.parent


def test_every_bundled_preset_is_marked_synthetic():
    entries = presets.available()
    assert entries
    for entry in entries:
        assert entry["synthetic"] is True
        assert "SYNTHETIC" in entry["note"]


def test_presets_load_as_real_objects_and_are_internally_consistent():
    for entry in presets.available():
        if entry["kind"] == "cell_context":
            context = presets.cell_context(entry["id"])
            assert context.source_genes
            assert context.synthetic is True
            assert len(set(context.source_genes)) == len(context.source_genes)
        else:
            signature = presets.disease_signature(entry["id"])
            assert signature.up or signature.down
            assert signature.synthetic is True
            assert not (set(signature.up) & set(signature.down))


def test_an_unknown_preset_says_what_is_available():
    with pytest.raises(ManifestError) as caught:
        presets.cell_context("no-such-preset")
    assert caught.value.path == "preset"
    assert "toy-fibroblast" in caught.value.expected


def test_a_preset_of_the_wrong_kind_is_refused():
    with pytest.raises(ManifestError, match="not a cell_context"):
        presets.cell_context("toy-inflammatory")


def test_a_rejected_manifest_names_the_field_and_the_fix():
    from cell_lab.manifest import Hypothesis

    with pytest.raises(ManifestError) as caught:
        Hypothesis(statement="metformin reverses it", refutation="  ")
    error = caught.value.to_dict()
    assert error["path"] == "hypothesis.refutation"
    assert error["expected"]
    assert error["fix"]
    assert error["got"] == "  "


def test_an_error_omits_fields_it_does_not_know():
    error = ManifestError("something went wrong")
    assert error.to_dict() == {"detail": "something went wrong"}


def test_the_cli_emits_the_structured_error_on_exit_two(tmp_path, capsys):
    from cell_lab.cli import main

    bad = json.loads((ROOT / "examples" / "manifest.example.json").read_text())
    bad["disease_signature"]["down"] = bad["disease_signature"]["up"][:3]
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(bad))

    assert main(["validate", str(path)]) == 2
    payload = json.loads(capsys.readouterr().out)
    assert payload["error"] == "manifest"
    assert payload["path"] == "disease_signature"
    assert payload["expected"]
    assert payload["fix"]


def test_scaffold_from_one_argument_is_valid_and_says_what_is_missing():
    manifest, attention = scaffold(
        perturbation="metformin", smiles="CN(C)C(N)=NC(N)=N"
    )
    assert Manifest.from_dict(manifest.to_dict()).sha256() == manifest.sha256()
    joined = " ".join(attention)
    assert "cell_context" in joined
    assert "disease_signature" in joined
    assert "preamble" in joined
    assert summary(manifest, attention)["ready_for_a_real_run"] is False


def test_scaffold_refuses_to_invent_the_preamble():
    manifest, _ = scaffold(perturbation="metformin", smiles="C")
    assert manifest.preamble == ""


def test_the_smoke_preamble_is_labelled_as_a_placeholder():
    manifest, attention = scaffold(
        perturbation="metformin", smiles="C", smoke=True
    )
    assert manifest.preamble == PLACEHOLDER_PREAMBLE
    assert "PLACEHOLDER" in manifest.preamble
    assert any("placeholder" in note for note in attention)


def test_a_real_preamble_clears_that_warning():
    manifest, attention = scaffold(
        perturbation="metformin", smiles="C", preamble="THE REAL PREAMBLE"
    )
    assert not any("preamble" in note for note in attention)


def test_scaffolded_synthetic_inputs_produce_a_warning_in_the_result():
    manifest, _ = scaffold(perturbation="metformin", smiles="C", smoke=True)
    result = evaluate(manifest, build_runner(manifest, backend="fake"))
    joined = " ".join(result.warnings)
    assert "synthetic" in joined
    assert "placeholder" in joined


def test_scaffold_reads_a_real_gene_list_and_records_its_hash(tmp_path):
    path = tmp_path / "baseline.txt"
    path.write_text("ACTB\nGAPDH\ncol1a1\n")
    manifest, attention = scaffold(
        perturbation="metformin", smiles="C", baseline_file=path
    )
    assert manifest.cell_context.source_genes == ("ACTB", "GAPDH", "COL1A1")
    assert manifest.cell_context.sha256 == file_sha256(path)
    assert manifest.cell_context.synthetic is False
    assert not any("cell_context" in note for note in attention)


def test_an_empty_gene_list_file_is_refused_with_a_path(tmp_path):
    path = tmp_path / "empty.txt"
    path.write_text("\n\n")
    with pytest.raises(ManifestError) as caught:
        scaffold(perturbation="metformin", smiles="C", baseline_file=path)
    assert caught.value.path == "cell_context.source_genes"


def test_the_control_changes_one_thing_and_expects_nothing():
    manifest, _ = scaffold(perturbation="metformin", smiles="C")
    control = control_for(manifest)
    assert control.hypothesis.expected_direction == "none"
    assert control.disease_signature == manifest.disease_signature
    assert control.cell_context != manifest.cell_context
    assert control.run_set_id != manifest.run_set_id


def test_init_writes_a_manifest_and_smoke_tests_it(tmp_path, capsys):
    from cell_lab.cli import main

    code = main(
        [
            "init",
            "--perturbation",
            "metformin",
            "--smiles",
            "C",
            "--with-control",
            "--smoke-test",
            "--out-dir",
            str(tmp_path),
            "--record-dir",
            str(tmp_path / "records"),
        ]
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert Path(payload["manifest"]).is_file()
    assert Path(payload["control"]).is_file()
    assert payload["smoke_test"]["backend"] == "fake"
    assert payload["smoke_test"]["n_runs"] > 0
    assert payload["synthetic_inputs"] is True
    Manifest.load(payload["manifest"])


def test_doctor_reports_blockers_rather_than_raising():
    report = diagnose(check_network=False)
    assert report["schema"].startswith("cellgemma-agent-lab/")
    assert "fake" in report["usable_backends"]
    assert isinstance(report["blockers"], list)
    assert report["ok"] is (report["local_ready"] or report["remote_ready"])


def test_doctor_names_the_missing_token_when_there_is_none(monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)
    report = diagnose(check_network=False)
    assert report["hf_token_set"] is False
    assert any("HF_TOKEN" in b for b in report["blockers"])


def test_doctor_checks_the_floor_for_the_quantization_asked_about():
    assert diagnose(check_network=False, quantization="none")["vram_floor_gb"] > (
        diagnose(check_network=False, quantization="bnb-nf4")["vram_floor_gb"]
    )


def test_doctor_does_not_touch_the_network_when_told_not_to(monkeypatch):
    monkeypatch.setenv("CELL_LAB_ENDPOINT_URL", "https://127.0.0.1:9")
    assert diagnose(check_network=False)["endpoint_check"] is None


def _call(name, arguments):
    response = handle(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": name, "arguments": arguments},
        }
    )
    result = response["result"]
    return json.loads(result["content"][0]["text"]), result["isError"]


def test_mcp_initialize_and_list():
    init = handle({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert init["result"]["serverInfo"]["name"] == "cell-lab"
    tools = handle({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})["result"]
    names = {t["name"] for t in tools["tools"]}
    assert {"doctor", "scaffold_manifest", "evaluate_manifest", "get_schema"} <= names
    for tool in tools["tools"]:
        assert tool["description"]
        assert tool["inputSchema"]["type"] == "object"


def test_a_notification_gets_no_response():
    assert handle({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None


def test_an_unknown_method_is_a_jsonrpc_error():
    response = handle({"jsonrpc": "2.0", "id": 3, "method": "nope"})
    assert response["error"]["code"] == -32601


def test_mcp_scaffold_then_evaluate(tmp_path):
    payload, is_error = _call(
        "scaffold_manifest",
        {
            "perturbation": "metformin",
            "smiles": "C",
            "smoke": True,
            "out_dir": str(tmp_path),
        },
    )
    assert is_error is False
    result, is_error = _call(
        "evaluate_manifest", {"manifest": payload["manifest"], "backend": "fake"}
    )
    assert is_error is False
    assert result["outcome"]
    assert any("synthetic" in w for w in result["warnings"])


def test_mcp_reports_a_bad_manifest_as_structured_data(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"schema": "nope"}))
    payload, is_error = _call("validate_manifest", {"manifest": str(bad)})
    assert is_error is True
    assert payload["error"] == "manifest"
    assert payload["path"] == "schema"
    assert payload["fix"]


def test_mcp_never_raises_out_of_a_tool_call():
    payload, is_error = _call("hash_file", {"path": "/no/such/file"})
    assert is_error is True
    assert payload["detail"]


def test_an_unknown_tool_is_an_error_not_a_crash():
    payload, is_error = _call("drop_tables", {})
    assert is_error is True
    assert payload["error"] == "unknown_tool"


def test_tools_json_matches_the_server():
    committed = json.loads((ROOT / "tools.json").read_text())
    assert committed == tool_document()


def test_skill_md_has_frontmatter_and_warns_about_the_fake_backend():
    text = (ROOT / "SKILL.md").read_text()
    assert text.startswith("---\n")
    front = text.split("---", 2)[1]
    assert "name: cell-lab" in front
    assert "description:" in front
    assert "fake" in text
    assert "needs_attention" in text


def test_a_control_that_is_a_twin_of_the_lead_is_refused():
    """The failure this catches produced a real, convincing-looking result.

    The hypothesis, the lead and the notes never reach the model. So two
    manifests can hash differently, pass validation, and still send identical
    bytes - and with the same seed base they then return identical runs. The
    control's median lands exactly on the lead's and reads as a clean null
    when nothing was compared at all.
    """
    from dataclasses import replace

    from cell_lab.prompt import build_prompt
    from cell_lab.runners.fake import FakeRunner

    manifest, _ = scaffold(perturbation="metformin", smiles="C", smoke=True)
    twin = replace(
        manifest,
        hypothesis=replace(
            manifest.hypothesis, statement="control", expected_direction="none"
        ),
    )
    assert twin.run_set_id != manifest.run_set_id
    assert build_prompt(twin) == build_prompt(manifest)

    with pytest.raises(ManifestError) as caught:
        evaluate(manifest, FakeRunner(), control=twin)
    assert caught.value.path == "control"
    assert "same prompt" in str(caught.value)


def test_the_scaffolded_control_differs_in_what_the_model_sees():
    for context in ("toy-fibroblast", "toy-epithelial"):
        manifest, _ = scaffold(
            perturbation="metformin",
            smiles="C",
            context_preset=context,
            smoke=True,
        )
        control = control_for(manifest)
        assert (
            control.cell_context.source_genes
            != manifest.cell_context.source_genes
        )


def test_validate_flags_a_token_cap_too_small_for_the_scoring_window():
    manifest, _ = scaffold(
        perturbation="metformin", smiles="C", smoke=True, max_new_tokens=128
    )
    report = validate_manifest(manifest)
    assert report["expected_genes_per_run"] < 2 * manifest.stopping.top_k
    assert any("max_new_tokens" in a for a in report["advisories"])
    assert report["estimated_seconds_per_run"] > 0


def test_validate_is_quiet_about_the_cap_when_it_is_big_enough():
    manifest, _ = scaffold(
        perturbation="metformin", smiles="C", smoke=True, max_new_tokens=1024
    )
    report = validate_manifest(manifest)
    assert report["expected_genes_per_run"] >= 2 * manifest.stopping.top_k
    assert not any("max_new_tokens" in a for a in report["advisories"])


def _lead_and_control(**kwargs):
    manifest, _ = scaffold(
        perturbation="metformin", smiles="C", smoke=True, **kwargs
    )
    return manifest, control_for(manifest)


def _scoring_runner(manifest):
    """A fake runner that emits genes from the manifest's own signature, so
    both arms actually produce a spread rather than only parse failures."""
    from cell_lab.runners.fake import FakeRunner

    signature = manifest.disease_signature
    return FakeRunner(
        up_genes=tuple(signature.down[:20]),
        down_genes=tuple(signature.up[:20]),
        filler=tuple(manifest.cell_context.source_genes[:40]),
        jitter=0.1,
        length=60,
    )


def test_a_second_run_of_the_same_manifest_refuses_to_replace_the_record(tmp_path):
    """The record directory is keyed on the manifest hash, so a re-run lands
    on the same path. Overwriting is only ever right on purpose: the original
    cost GPU time and may carry an arm the replacement does not.
    """
    from cell_lab.record import RecordExists
    from cell_lab.runners.fake import FakeRunner

    manifest, control = _lead_and_control()
    first = evaluate(manifest, FakeRunner(), control=control, record_dir=tmp_path)
    assert Path(first.record_path).name == manifest.run_set_id

    with pytest.raises(RecordExists) as caught:
        evaluate(manifest, FakeRunner(), control=control, record_dir=tmp_path)
    assert Path(caught.value.path) == Path(first.record_path)
    assert "on_exists" in caught.value.to_dict()["fix"]


def test_a_replay_lands_beside_the_original_and_names_it(tmp_path):
    from cell_lab.runners.fake import FakeRunner

    manifest, control = _lead_and_control()
    first = evaluate(manifest, FakeRunner(), control=control, record_dir=tmp_path)
    original = json.loads((Path(first.record_path) / "record.json").read_text())

    second = evaluate(
        manifest,
        FakeRunner(),
        control=control,
        record_dir=tmp_path,
        on_exists="replay",
    )
    assert Path(second.record_path).parent.name == "replays"
    assert Path(second.record_path).parent.parent == Path(first.record_path)

    assert (
        json.loads((Path(first.record_path) / "record.json").read_text())
        == original
    )
    replay = json.loads((Path(second.record_path) / "record.json").read_text())
    assert replay["replay_of"] == str(Path(first.record_path))


def test_the_record_carries_the_control_manifest(tmp_path):
    """Without it a replay can only re-run the lead, and the record it writes
    would drop the arm that gives the score its meaning.
    """

    manifest, control = _lead_and_control()
    result = evaluate(
        manifest, _scoring_runner(manifest), control=control, record_dir=tmp_path
    )
    root = Path(result.record_path)

    assert result.control is not None
    assert (root / "control-manifest.json").exists()
    assert Manifest.load(root / "control-manifest.json").sha256() == control.sha256()
    assert sorted(p.name for p in (root / "control-runs").iterdir())


def test_a_replay_re_runs_the_control_and_keeps_the_original(tmp_path):
    from cell_lab.service import reproduce

    manifest, control = _lead_and_control()
    runner = _scoring_runner(manifest)
    first = evaluate(manifest, runner, control=control, record_dir=tmp_path)
    root = Path(first.record_path)
    before = (root / "record.json").read_text()

    report = reproduce(root, runner, record_dir=tmp_path)
    assert report["control_replayed"] is True
    assert report["comparable"] is True
    assert report["original_control_overlap"] is not None
    assert report["fresh_control_overlap"] == report["original_control_overlap"]
    assert (root / "record.json").read_text() == before


def test_a_replay_of_a_control_less_record_says_the_comparison_is_partial(tmp_path):
    from cell_lab.runners.fake import FakeRunner
    from cell_lab.service import reproduce

    manifest, _ = _lead_and_control()
    first = evaluate(manifest, FakeRunner(), record_dir=tmp_path)
    report = reproduce(Path(first.record_path), FakeRunner(), record_dir=tmp_path)
    assert report["control_replayed"] is False
    assert "no control" in report["control_note"]


def test_init_and_validate_agree_that_a_supplied_placeholder_is_a_placeholder():
    """Routing the placeholder in through --preamble-file is still a
    placeholder. The check is on content, so init cannot clear a warning that
    validate goes on raising.
    """
    manifest, attention = scaffold(
        perturbation="metformin", smiles="C", preamble=PLACEHOLDER_PREAMBLE
    )
    assert any("preamble" in note for note in attention)
    assert any("preamble" in w for w in validate_manifest(manifest)["advisories"])


def test_the_prompt_verb_hashes_what_the_model_actually_receives():
    from cell_lab.service import rendered_prompt

    manifest, _ = scaffold(perturbation="metformin", smiles="C", smoke=True)
    control = control_for(manifest)
    lead = rendered_prompt(manifest)
    other = rendered_prompt(control)

    assert lead["prompt_sha256"] != other["prompt_sha256"]
    assert lead["characters"] == len(lead["prompt"])
    assert any(t["name"] == "render_prompt" for t in tool_document()["tools"])


def test_record_exists_refuses_before_any_generation(tmp_path):
    """The refusal has to land before the GPU time, not after it. On the fake
    backend the difference is invisible; on real hardware it is the whole run.
    """
    from cell_lab.record import RecordExists
    from cell_lab.runners.fake import FakeRunner

    class CountingRunner(FakeRunner):
        calls = 0

        def generate(self, *args, **kwargs):
            type(self).calls += 1
            return super().generate(*args, **kwargs)

    manifest, control = _lead_and_control()
    evaluate(manifest, FakeRunner(), control=control, record_dir=tmp_path)

    runner = CountingRunner()
    with pytest.raises(RecordExists):
        evaluate(manifest, runner, control=control, record_dir=tmp_path)
    assert CountingRunner.calls == 0


def test_a_replay_names_both_paths_and_says_the_control_was_replayed(tmp_path):
    from cell_lab.service import reproduce

    manifest, control = _lead_and_control()
    runner = _scoring_runner(manifest)
    first = evaluate(manifest, runner, control=control, record_dir=tmp_path)
    assert first.control is not None

    report = reproduce(Path(first.record_path), runner, record_dir=tmp_path)
    assert report["replayed_record"] == str(Path(first.record_path))
    assert Path(report["replay_path"]).parent.name == "replays"
    assert report["control_replayed"] is True
    assert "Both arms were replayed" in report["control_note"]


def test_doctor_calls_health_rather_than_only_opening_a_socket():
    """A listening port is not a live server: the one that died mid-session
    still accepted connections and then reset the request.
    """
    import socket as socket_module
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    from cell_lab.doctor import _reachable, _socket_open

    class Resetting(BaseHTTPRequestHandler):
        def do_GET(self):
            self.connection.setsockopt(
                socket_module.SOL_SOCKET,
                socket_module.SO_LINGER,
                __import__("struct").pack("ii", 1, 0),
            )
            self.connection.close()

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Resetting)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}"
    try:
        assert _socket_open(url)["ok"] is True
        check = _reachable(url)
        assert check["ok"] is False
        assert check["checked"].endswith("/health")
    finally:
        server.shutdown()
