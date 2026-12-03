"""Check whether this machine can run a screen, and report everything wrong at once.

GPU and VRAM against the chosen precision, installed packages, ``HF_TOKEN``,
and whether a configured endpoint answers. Runs before any weights download.
"""

from __future__ import annotations

import importlib.metadata
import os
import shutil
import socket
import sys
from typing import Any
from urllib.parse import urlparse

from .runners.factory import (
    ENV_BACKEND,
    ENV_ENDPOINT,
    ENV_KEY,
    ENV_URL,
    LEGACY_ENV_KEY,
    LEGACY_ENV_PREFIX,
    LEGACY_ENV_URL,
)

#: Packages only the local backend needs.
LOCAL_PACKAGES = ("torch", "transformers", "accelerate", "bitsandbytes")

#: Rough floors, in GB of VRAM, from the model card plus KV-cache headroom.
VRAM_FLOOR_GB = {"bnb-nf4": 8.0, "bnb-int8": 12.0, "none": 24.0}


def _version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _torch_report() -> dict[str, Any]:
    out: dict[str, Any] = {"installed": _version("torch") is not None}
    if not out["installed"]:
        return out
    try:
        import torch  # noqa: PLC0415
    except Exception as exc:
        out["import_error"] = f"{type(exc).__name__}: {exc}"
        return out
    out["version"] = torch.__version__
    out["cuda_available"] = bool(torch.cuda.is_available())
    out["cuda_built"] = getattr(torch.version, "cuda", None)
    devices = []
    if out["cuda_available"]:
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            devices.append(
                {
                    "index": i,
                    "name": props.name,
                    "vram_gb": round(props.total_memory / 1024**3, 1),
                }
            )
    out["devices"] = devices
    out["largest_vram_gb"] = max((d["vram_gb"] for d in devices), default=0.0)
    return out


def _reachable(url: str, timeout: float = 3.0) -> dict[str, Any]:
    """Whether the service answers, not merely whether a socket opens.

    A dead-but-listening server, or one whose weights fell out from under it,
    accepts a TCP connection and then resets the request. So this asks
    ``GET /health`` and reports what came back; ``ok`` means the endpoint
    answered, and ``model_loaded`` whether it says it holds the weights.
    """
    import json as _json
    import urllib.error
    import urllib.request

    parsed = urlparse(url if "//" in url else f"//{url}")
    host = parsed.hostname
    if not host:
        return {"url": url, "ok": False, "detail": "could not parse a host"}
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    base = url if "//" in url else f"http://{url}"
    health = base.rstrip("/") + "/health"
    try:
        with urllib.request.urlopen(health, timeout=timeout) as response:
            body: dict[str, Any] = {}
            try:
                body = _json.loads(response.read().decode("utf-8"))
            except (ValueError, UnicodeDecodeError):
                pass
            return {
                "url": url,
                "host": host,
                "port": port,
                "ok": True,
                "checked": health,
                "status": response.status,
                "model_loaded": body.get("ok"),
                "model": body.get("model"),
            }
    except urllib.error.HTTPError as exc:
        return {
            "url": url,
            "host": host,
            "port": port,
            "ok": False,
            "checked": health,
            "status": exc.code,
            "detail": (
                f"HTTP {exc.code} from /health; the port is open but the "
                "service is not answering as a CellLab server"
            ),
        }
    except (OSError, urllib.error.URLError) as exc:
        reason = getattr(exc, "reason", exc)
        return {
            "url": url,
            "host": host,
            "port": port,
            "ok": False,
            "checked": health,
            "detail": f"{type(exc).__name__}: {reason}",
        }


def _socket_open(url: str, timeout: float = 3.0) -> dict[str, Any]:
    """Whether a TCP connection opens at all, to tell apart "nothing is
    listening" from "something is listening but not answering"."""
    parsed = urlparse(url if "//" in url else f"//{url}")
    host = parsed.hostname
    if not host:
        return {"url": url, "ok": False, "detail": "could not parse a host"}
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return {"url": url, "host": host, "port": port, "ok": True}
    except OSError as exc:
        return {
            "url": url,
            "host": host,
            "port": port,
            "ok": False,
            "detail": f"{type(exc).__name__}: {exc}",
        }


def _env_name(name: str) -> str:
    return LEGACY_ENV_PREFIX + name.removeprefix("CELL_LAB_")


def diagnose(
    *, quantization: str = "bnb-nf4", check_network: bool = True
) -> dict[str, Any]:
    """Everything worth knowing before a first run, as one object."""
    env = os.environ
    hf_token = env.get("HF_TOKEN") or env.get("HUGGING_FACE_HUB_TOKEN")

    endpoint_url = (
        env.get(ENV_URL)
        or env.get(_env_name(ENV_URL))
        or env.get(LEGACY_ENV_URL)
        or env.get(ENV_ENDPOINT)
        or env.get(_env_name(ENV_ENDPOINT))
    )
    endpoint_token = (
        env.get(ENV_KEY) or env.get(_env_name(ENV_KEY)) or env.get(LEGACY_ENV_KEY)
    )

    torch_report = _torch_report()
    packages = {name: _version(name) for name in LOCAL_PACKAGES}
    floor = VRAM_FLOOR_GB.get(quantization, VRAM_FLOOR_GB["none"])
    vram = torch_report.get("largest_vram_gb", 0.0)

    blockers: list[str] = []
    notes: list[str] = []

    local_ready = True
    if packages["torch"] is None or packages["transformers"] is None:
        local_ready = False
        blockers.append(
            "hf_local needs torch and transformers: pip install -e '.[local]'"
        )
    if quantization.startswith("bnb"):
        if packages["bitsandbytes"] is None:
            local_ready = False
            blockers.append(
                f"quantization {quantization!r} needs bitsandbytes: "
                "pip install -e '.[local]'"
            )
        if not torch_report.get("cuda_available"):
            local_ready = False
            blockers.append(
                f"quantization {quantization!r} needs an NVIDIA CUDA GPU and "
                "none is visible. Serve a GGUF build through Ollama or LM "
                "Studio and use --backend openai_compat, or point --backend "
                "http_api at a server."
            )
    if torch_report.get("cuda_available") and vram and vram + 0.5 < floor:
        local_ready = False
        blockers.append(
            f"{vram} GB of VRAM is below the ~{floor:g} GB floor for "
            f"{quantization!r}. Try bnb-nf4, or use a remote backend."
        )
    if hf_token is None:
        local_ready = False
        blockers.append(
            "HF_TOKEN is not set and google/cellgemma-e4b is gated. Accept the "
            "licence on the model page, then export HF_TOKEN."
        )

    remote_ready = bool(endpoint_url)
    endpoint_check: dict[str, Any] | None = None
    if endpoint_url and check_network:
        endpoint_check = _reachable(endpoint_url)
        if not endpoint_check["ok"]:
            endpoint_check["socket_open"] = _socket_open(endpoint_url)["ok"]
        elif endpoint_check.get("model_loaded") is False:
            notes.append(
                "the endpoint answers but reports no model loaded; it is "
                "probably still loading weights"
            )
        if not endpoint_check["ok"]:
            remote_ready = False
            listening = endpoint_check.get("socket_open")
            notes.append(
                f"configured endpoint did not answer /health: {endpoint_url}"
                + (
                    "; the port is open, so something is listening but not "
                    "serving - check whether the process died"
                    if listening
                    else "; nothing is listening on that port"
                )
            )
    if endpoint_url and not endpoint_token:
        notes.append(
            f"an endpoint is configured but {ENV_KEY} is not set; the server "
            "will see unauthenticated requests"
        )

    ollama = shutil.which("ollama")
    if ollama:
        notes.append(
            "ollama is on PATH: `--backend openai_compat --endpoint "
            "http://localhost:11434/v1` works once a build is pulled"
        )

    usable = []
    if local_ready:
        usable.append("hf_local")
    if remote_ready:
        usable.append("http_api")
    usable.append("fake")

    return {
        "schema": "cellgemma-agent-lab/doctor/1",
        "python": sys.version.split()[0],
        "platform": sys.platform,
        "hf_token_set": hf_token is not None,
        "torch": torch_report,
        "packages": packages,
        "quantization_checked": quantization,
        "vram_floor_gb": floor,
        "env": {
            ENV_BACKEND: env.get(ENV_BACKEND) or env.get(_env_name(ENV_BACKEND)),
            ENV_URL: endpoint_url,
            ENV_KEY: "set" if endpoint_token else None,
        },
        "endpoint_check": endpoint_check,
        "local_ready": local_ready,
        "remote_ready": remote_ready,
        "usable_backends": usable,
        "blockers": blockers,
        "notes": notes,
        "ok": bool(local_ready or remote_ready),
    }


__all__ = ["diagnose", "LOCAL_PACKAGES", "VRAM_FLOOR_GB"]
