"""Call a CellGemma server over HTTPS at ``POST <base>/predict``.

    {"formatted_prompt": "...", "max_new_tokens": 1024, "temperature": 0.7,
     "seed": 7}
    200 {"raw_response": "...", "upregulated_genes": [...],
         "downregulated_genes": [...]}

The ranking is parsed from ``raw_response``, since two unordered lists have
thrown the order away; the lists are a cross-check and a disagreement becomes a
warning. ``seed`` is sent but a server need not honour it.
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
class HTTPAPIRunner:
    """A remote GPU server exposing ``/predict``."""

    url: str = ""
    api_key: str = ""
    #: The format the server speaks, for the gene-list cross-check.
    dialect_id: str = ""
    timeout_s: float = 180.0
    auth_header: str = "Authorization"
    auth_scheme: str = "Bearer"
    name: str = "http_api"
    verify_gene_lists: bool = True
    extra_body: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.url:
            raise RunnerError(
                "the remote backend needs a URL: set runner.endpoint in the "
                "manifest, pass --endpoint, or set CELL_LAB_ENDPOINT_URL"
            )

    @property
    def predict_url(self) -> str:
        url = self.url.rstrip("/")
        return url if url.endswith("/predict") else url + "/predict"

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            value = (
                f"{self.auth_scheme} {self.api_key}".strip()
                if self.auth_scheme
                else self.api_key
            )
            headers[self.auth_header] = value
        return headers

    def generate(
        self, prompt: str, *, seed: int, temperature: float, max_new_tokens: int
    ) -> Completion:
        payload: dict[str, object] = {
            "formatted_prompt": prompt,
            "max_new_tokens": max_new_tokens,
            "temperature": temperature,
            "seed": seed,
            **self.extra_body,
        }
        request = urllib.request.Request(
            self.predict_url,
            data=json.dumps(payload).encode("utf-8"),
            headers=self._headers(),
            method="POST",
        )

        started = time.monotonic()
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                body = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:500]
            hint = ""
            if exc.code in (401, 403):
                hint = " (the API key was rejected or missing)"
            raise RunnerError(
                f"{self.predict_url} returned {exc.code}{hint}: {detail}"
            ) from exc
        except urllib.error.URLError as exc:
            raise RunnerError(
                f"could not reach {self.predict_url}: {exc.reason}"
            ) from exc
        except TimeoutError as exc:
            raise RunnerError(
                f"{self.predict_url} did not answer within {self.timeout_s:.0f}s; "
                "raise timeout_s, or lower max_new_tokens"
            ) from exc

        text = body.get("raw_response")
        if not isinstance(text, str) or not text.strip():
            raise RunnerError(
                "the response has no usable 'raw_response' field. The ranking "
                f"cannot be recovered from gene lists alone. Got: {str(body)[:300]}"
            )

        extra: dict[str, str] = {"url": self.predict_url}
        if self.verify_gene_lists:
            mismatch = self._cross_check(text, body)
            if mismatch:
                extra["gene_list_mismatch"] = mismatch

        return Completion(
            text=text,
            seed=seed,
            elapsed_s=time.monotonic() - started,
            tokens=int(body.get("tokens") or 0),
            backend=f"{self.name}:{self.predict_url}",
            extra=extra,
        )

    def _cross_check(self, text: str, body: dict) -> str:
        """Compare the server's own gene lists against parsing the raw text.

        Parsing goes through the dialect, because what counts as readable
        output is a property of the format, not of this transport.
        """
        from ..dialects import get as get_dialect
        from ..parse import ParseError

        claimed_up = {str(g).upper() for g in (body.get("upregulated_genes") or [])}
        claimed_down = {str(g).upper() for g in (body.get("downregulated_genes") or [])}
        if not claimed_up and not claimed_down:
            return ""

        try:
            parsed = get_dialect(self.dialect_id).parse(text)
        except ParseError:
            return "raw_response does not parse, but the server returned gene lists"

        missing_up = claimed_up - set(parsed.up)
        missing_down = claimed_down - set(parsed.down)
        if missing_up or missing_down:
            return (
                f"{len(missing_up)} up and {len(missing_down)} down gene(s) in the "
                "server's lists are not in raw_response; scoring uses raw_response"
            )
        return ""

    def describe(self) -> dict[str, str]:
        return {
            "backend": self.name,
            "url": self.predict_url,
            "authenticated": "yes" if self.api_key else "no",
            "timeout_s": str(self.timeout_s),
        }
