"""The two modes a user configures: local, and a remote server over HTTP.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from cell_lab import RunnerSpec, evaluate
from cell_lab.runners.factory import (
    ConfigError,
    build_runner,
    resolve_mode,
)
from cell_lab.runners.http_api import HTTPAPIRunner, RunnerError

from test_core import DOWN, UP, make_manifest

GENES = " ".join([f"-{g}" for g in UP] + [f"+{g}" for g in DOWN] + ["+G001", "-G002"])


class _Handler(BaseHTTPRequestHandler):
    received: list[dict] = []
    reply: dict = {}
    status: int = 200
    require_key: str = ""

    def do_POST(self):  # noqa: N802 - http.server's interface
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length) or b"{}")
        type(self).received.append(
            {"path": self.path, "body": body, "headers": dict(self.headers)}
        )

        if type(self).require_key:
            expected = f"Bearer {type(self).require_key}"
            if self.headers.get("Authorization") != expected:
                self._send(403, {"detail": "bad key"})
                return

        self._send(type(self).status, type(self).reply)

    def _send(self, code: int, payload: dict) -> None:
        raw = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def log_message(self, *args):
        pass


@pytest.fixture
def server():
    _Handler.received = []
    _Handler.status = 200
    _Handler.require_key = ""
    _Handler.reply = {
        "raw_response": GENES,
        "upregulated_genes": list(DOWN),
        "downregulated_genes": list(UP),
    }
    httpd = HTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_port}"
    httpd.shutdown()


def test_remote_sends_the_agreed_request_shape(server):
    runner = HTTPAPIRunner(url=server, api_key="k")
    runner.generate("PROMPT", seed=7, temperature=0.7, max_new_tokens=512)

    call = _Handler.received[-1]
    assert call["path"] == "/predict"
    assert call["body"] == {
        "formatted_prompt": "PROMPT",
        "max_new_tokens": 512,
        "temperature": 0.7,
        "seed": 7,
    }
    assert call["headers"]["Authorization"] == "Bearer k"


def test_predict_is_appended_once(server):
    HTTPAPIRunner(url=server + "/predict").generate(
        "P", seed=0, temperature=0.7, max_new_tokens=8
    )
    assert _Handler.received[-1]["path"] == "/predict"


def test_scoring_reads_raw_response_not_the_gene_lists(server):
    completion = HTTPAPIRunner(url=server).generate(
        "P", seed=0, temperature=0.7, max_new_tokens=8
    )
    assert completion.text == GENES
    assert "gene_list_mismatch" not in completion.extra


def test_a_server_whose_lists_disagree_with_its_text_is_flagged(server):
    _Handler.reply = {
        "raw_response": "+AAA -BBB",
        "upregulated_genes": ["AAA", "NOTINTEXT"],
        "downregulated_genes": ["BBB"],
    }
    completion = HTTPAPIRunner(url=server).generate(
        "P", seed=0, temperature=0.7, max_new_tokens=8
    )
    assert "gene_list_mismatch" in completion.extra


def test_a_response_without_raw_response_is_refused(server):
    _Handler.reply = {"upregulated_genes": ["AAA"], "downregulated_genes": ["BBB"]}
    with pytest.raises(RunnerError, match="raw_response"):
        HTTPAPIRunner(url=server).generate(
            "P", seed=0, temperature=0.7, max_new_tokens=8
        )


def test_a_rejected_key_says_so_plainly(server):
    _Handler.require_key = "correct"
    with pytest.raises(RunnerError, match="rejected or missing"):
        HTTPAPIRunner(url=server, api_key="wrong").generate(
            "P", seed=0, temperature=0.7, max_new_tokens=8
        )


def test_the_remote_timeout_is_generous_by_default():
    assert HTTPAPIRunner(url="https://example.invalid").timeout_s >= 180


def test_a_remote_backend_with_no_url_is_refused():
    with pytest.raises(RunnerError, match="needs a URL"):
        HTTPAPIRunner()


def test_evaluate_works_end_to_end_against_a_remote_server(server):
    manifest = make_manifest(
        runner=RunnerSpec(backend="http_api", endpoint=server)
    )
    result = evaluate(
        manifest, HTTPAPIRunner(url=server), experimental_scoring=True
    )

    assert result.n_runs > 0
    assert result.backend["mode"] == "remote"
    assert result.agreement is not None
    assert result.spread.median > 0.5
    json.dumps(result.to_dict())


def test_the_manifest_can_select_the_remote_backend():
    manifest = make_manifest(
        runner=RunnerSpec(backend="http_api", endpoint="https://gpu.example/predict")
    )
    runner = build_runner(manifest, env={})
    assert resolve_mode(runner.describe()["backend"]) == "remote"


def test_the_environment_supplies_the_url_and_key_so_the_manifest_need_not():
    manifest = make_manifest(runner=RunnerSpec(backend="http_api"))
    runner = build_runner(
        manifest,
        env={"CELL_LAB_ENDPOINT_URL": "https://gpu.example", "CELL_LAB_ENDPOINT_TOKEN": "sk"},
    )
    assert runner.describe()["authenticated"] == "yes"
    assert runner.describe()["url"] == "https://gpu.example/predict"


def test_a_manifest_has_nowhere_to_put_a_key():
    """A manifest is meant to be published, so it must not be able to hold a secret."""
    manifest = make_manifest(
        runner=RunnerSpec(backend="http_api", endpoint="https://gpu.example")
    )
    runner_fields = set(manifest.to_dict()["runner"])
    assert not {"api_key", "token", "secret", "password"} & runner_fields


def test_an_explicit_argument_beats_the_manifest_and_the_environment():
    manifest = make_manifest(
        runner=RunnerSpec(backend="http_api", endpoint="https://from-manifest")
    )
    runner = build_runner(
        manifest,
        endpoint="https://from-argument",
        env={"CELL_LAB_ENDPOINT_URL": "https://from-env"},
    )
    assert runner.describe()["url"].startswith("https://from-argument")


def test_remote_with_no_url_anywhere_names_all_three_places():
    manifest = make_manifest(runner=RunnerSpec(backend="http_api"))
    with pytest.raises(ConfigError, match="manifest.*--endpoint.*CELL_LAB_ENDPOINT_URL"):
        build_runner(manifest, env={})


def test_bitsandbytes_without_cuda_is_refused_with_a_route_out():
    manifest = make_manifest(
        runner=RunnerSpec(backend="hf_local", quantization="bnb-nf4")
    )
    with pytest.raises(ConfigError, match="NVIDIA CUDA GPU"):
        build_runner(manifest, env={})


def test_an_unknown_backend_is_refused():
    with pytest.raises(ConfigError, match="unknown backend"):
        build_runner(RunnerSpec(), backend="telepathy", env={})


def test_local_openai_compatible_server_is_a_local_mode():
    runner = build_runner(RunnerSpec(backend="openai_compat"), env={})
    assert resolve_mode(runner.describe()["backend"]) == "local"


def test_the_legacy_endpoint_env_names_still_work():
    runner = build_runner(
        make_manifest(runner=RunnerSpec(backend="http_api")),
        env={"CELLGEMMA_API_URL": "https://legacy.example", "CELLGEMMA_API_KEY": "sk"},
    )
    assert runner.url == "https://legacy.example"
    assert runner.api_key == "sk"


def test_the_pre_rename_env_prefix_still_works():
    runner = build_runner(
        make_manifest(runner=RunnerSpec(backend="http_api")),
        env={
            "PEPNCELL_ENDPOINT_URL": "https://old.example",
            "PEPNCELL_ENDPOINT_TOKEN": "sk-old",
        },
    )
    assert runner.url == "https://old.example"
    assert runner.api_key == "sk-old"


def test_the_example_servers_response_shape_satisfies_the_client():
    """examples/serve.py and HTTPAPIRunner must not drift apart.

    The server computes its own gene lists; the client cross-checks them
    against raw_response. If either side changed its reading, this fails here
    rather than as a warning on a real run.
    """
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parent.parent / "examples" / "serve.py"
    spec = importlib.util.spec_from_file_location("cellgemma_serve", path)
    assert spec and spec.loader
    serve = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(serve)

    raw = "+AAA -BBB +CCC -DDD +AAA"
    up, down = serve.split_signs(raw)
    assert up == ["AAA", "CCC"]
    assert down == ["BBB", "DDD"]

    body = {
        "raw_response": raw,
        "upregulated_genes": up,
        "downregulated_genes": down,
        "tokens": 5,
    }
    runner = HTTPAPIRunner(url="https://unused.example")
    assert runner._cross_check(raw, body) == ""
