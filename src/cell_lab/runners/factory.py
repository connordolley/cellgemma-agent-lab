"""Decide whether a run goes local or remote, and build that runner.

Resolution order, most specific first: explicit arguments, the manifest's
``runner`` block, the environment, then defaults. The manifest wins for
anything that changes the science, such as quantization; the environment wins
for anything about this machine, such as a URL or a key. A key is never read
from a manifest, so a manifest stays safe to publish.
"""

from __future__ import annotations

import os
from typing import Any

from ..manifest import Manifest, RunnerSpec
from .base import Runner

LOCAL_BACKENDS = {"hf_local", "openai_compat"}
REMOTE_BACKENDS = {"http_api"}
ALL_BACKENDS = LOCAL_BACKENDS | REMOTE_BACKENDS | {"fake"}

#: Environment variables, so a token never has to live in a manifest.
#:
#: There is no vendor API for CellGemma, so none of these name one. The
#: endpoint is a server the operator stands up themselves, holding the weights,
#: and the token is what stops strangers spending their GPU time. It is a
#: credential for *their* box, which is why it is read from the environment and
#: has nowhere to live in a published manifest.
ENV_BACKEND = "CELL_LAB_BACKEND"
ENV_URL = "CELL_LAB_ENDPOINT_URL"
ENV_KEY = "CELL_LAB_ENDPOINT_TOKEN"
ENV_ENDPOINT = "CELL_LAB_ENDPOINT"
ENV_TIMEOUT = "CELL_LAB_TIMEOUT_S"

#: Earlier names, read as a fallback so an existing shell keeps working.
LEGACY_ENV_URL = "CELLGEMMA_API_URL"
LEGACY_ENV_KEY = "CELLGEMMA_API_KEY"
LEGACY_ENV_PREFIX = "PEPNCELL_"


def _env(env: dict[str, str], name: str, *fallbacks: str) -> str | None:
    """Read ``name``, then the pre-rename spelling, then explicit fallbacks."""
    legacy = LEGACY_ENV_PREFIX + name.removeprefix("CELL_LAB_")
    for key in (name, legacy, *fallbacks):
        value = env.get(key)
        if value:
            return value
    return None


class ConfigError(ValueError):
    """The backend cannot be built from what was configured."""


def _cuda_available() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def resolve_mode(backend: str) -> str:
    """"local", "remote" or "stub", for messages and records."""
    if backend in REMOTE_BACKENDS:
        return "remote"
    if backend == "fake":
        return "stub"
    return "local"


def build_runner(
    spec: RunnerSpec | Manifest | None = None,
    *,
    backend: str | None = None,
    endpoint: str | None = None,
    api_key: str | None = None,
    model: str | None = None,
    revision: str | None = None,
    quantization: str | None = None,
    timeout_s: float | None = None,
    env: dict[str, str] | None = None,
) -> Runner:
    """Build the backend the user configured.

    ``spec`` may be a :class:`RunnerSpec` or a whole :class:`Manifest`.
    """
    model_spec = spec.model if isinstance(spec, Manifest) else None
    if isinstance(spec, Manifest):
        model = model or spec.model.repo
        revision = revision or spec.model.revision or None
        spec = spec.runner

    spec = spec or RunnerSpec()
    env = os.environ if env is None else env

    backend = backend or _env(env, ENV_BACKEND) or spec.backend
    if backend not in ALL_BACKENDS:
        raise ConfigError(
            f"unknown backend {backend!r}; expected one of {sorted(ALL_BACKENDS)}"
        )

    quantization = quantization or spec.quantization or "none"

    if backend == "fake":
        from .fake import FakeRunner

        return FakeRunner(filler=tuple(f"G{i:03d}" for i in range(200)))

    if backend == "http_api":
        url = endpoint or _env(env, ENV_URL, LEGACY_ENV_URL) or spec.endpoint
        if not url:
            raise ConfigError(
                "the remote backend needs a URL. Set runner.endpoint in the "
                f"manifest, pass --endpoint, or set {ENV_URL}."
            )
        from .http_api import HTTPAPIRunner

        return HTTPAPIRunner(
            url=url,
            dialect_id=model_spec.dialect if model_spec else "",
            api_key=(
                api_key
                if api_key is not None
                else _env(env, ENV_KEY, LEGACY_ENV_KEY) or ""
            ),
            timeout_s=_timeout(timeout_s, env, default=180.0),
        )

    if backend == "openai_compat":
        from .openai_compat import OpenAICompatRunner

        return OpenAICompatRunner(
            endpoint=endpoint
            or _env(env, ENV_ENDPOINT)
            or spec.endpoint
            or "http://localhost:11434/v1",
            model=model or "cellgemma-e4b",
            api_key=(
                api_key
                if api_key is not None
                else _env(env, ENV_KEY, LEGACY_ENV_KEY) or ""
            ),
            timeout_s=_timeout(timeout_s, env, default=900.0),
        )

    if quantization.startswith("bnb") and not _cuda_available():
        raise ConfigError(
            f"quantization {quantization!r} uses bitsandbytes, which needs an "
            "NVIDIA CUDA GPU, and none is visible here. On Apple Silicon or a "
            "CPU-only machine, serve a GGUF build through Ollama or LM Studio "
            "and use the openai_compat backend, or point at a remote server "
            "with the http_api backend."
        )

    from ..dialects import get as get_dialect
    from .hf_local import HFLocalRunner

    dialect = get_dialect(model_spec.dialect if model_spec else None)
    stop_token = (model_spec.stop_token if model_spec else "") or (
        dialect.stop_tokens[0] if dialect.stop_tokens else ""
    )

    return HFLocalRunner(
        repo=model or "google/cellgemma-e4b",
        revision=revision,
        quantization=quantization,
        dtype=spec.dtype or "bfloat16",
        stop_token=stop_token,
        add_special_tokens=dialect.add_special_tokens,
    )


def _timeout(explicit: float | None, env: dict[str, str], *, default: float) -> float:
    if explicit is not None:
        return explicit
    raw = _env(env, ENV_TIMEOUT)
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ConfigError(f"{ENV_TIMEOUT} must be a number, got {raw!r}") from exc


def describe_config(runner: Runner) -> dict[str, Any]:
    """What to put in a record so a reader knows where the numbers came from."""
    described = runner.describe()
    return {
        "mode": resolve_mode(described.get("backend", "")),
        **described,
    }
