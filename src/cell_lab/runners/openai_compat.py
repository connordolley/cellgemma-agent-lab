"""Run against anything speaking the OpenAI completions API.

Ollama, LM Studio, vLLM, SGLang. Uses ``/v1/completions``, not the chat
endpoint, so the trained template reaches the model unwrapped. CellGemma has no
serverless Inference Provider, so there is no pay-per-call endpoint for this.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field

from .base import Completion


class RunnerError(RuntimeError):
    """The backend could not be reached or returned something unusable."""


@dataclass
class OpenAICompatRunner:
    """A local or rented server exposing /v1/completions."""

    endpoint: str = "http://localhost:11434/v1"
    model: str = "cellgemma-e4b"
    api_key: str = ""
    timeout_s: float = 900.0
    name: str = "openai_compat"
    extra_body: dict[str, object] = field(default_factory=dict)

    def generate(
        self, prompt: str, *, seed: int, temperature: float, max_new_tokens: int
    ) -> Completion:
        payload: dict[str, object] = {
            "model": self.model,
            "prompt": prompt,
            "temperature": temperature,
            "max_tokens": max_new_tokens,
            "seed": seed,
            **self.extra_body,
        }
        request = urllib.request.Request(
            self.endpoint.rstrip("/") + "/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                **({"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}),
            },
            method="POST",
        )

        started = time.monotonic()
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                body = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:  # pragma: no cover - needs a server
            detail = exc.read().decode("utf-8", "replace")[:500]
            raise RunnerError(f"{self.endpoint} returned {exc.code}: {detail}") from exc
        except urllib.error.URLError as exc:  # pragma: no cover - needs a server
            raise RunnerError(f"could not reach {self.endpoint}: {exc.reason}") from exc

        try:
            text = body["choices"][0]["text"]
        except (KeyError, IndexError) as exc:  # pragma: no cover - needs a server
            raise RunnerError(f"unexpected response shape: {str(body)[:300]}") from exc

        usage = body.get("usage") or {}
        return Completion(
            text=text,
            seed=seed,
            elapsed_s=time.monotonic() - started,
            tokens=int(usage.get("completion_tokens", 0) or 0),
            backend=f"{self.name}:{self.model}",
        )

    def describe(self) -> dict[str, str]:
        return {
            "backend": self.name,
            "endpoint": self.endpoint,
            "model": self.model,
        }
