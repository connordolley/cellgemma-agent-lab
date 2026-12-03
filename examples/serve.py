"""Reference server for the `remote` backend: a worked example, not a product.

Implements the contract in ``cell_lab.runners.http_api``:

    POST /predict  with  {"formatted_prompt": ..., "max_new_tokens": ...,
                          "temperature": ..., "seed": ...}
    200 {"raw_response": ..., "upregulated_genes": [...],
         "downregulated_genes": [...], "tokens": 812}
    GET /health

Standard library plus torch and transformers, so there is nothing to install
beyond the model stack. One worker behind one lock: a single GPU cannot serve
two generations at once, and queueing beats thrashing VRAM.

    HF_TOKEN=hf_...  CELL_LAB_SERVER_TOKEN=...  python3 serve.py

    HF_TOKEN               required; google/cellgemma-e4b is gated
    CELL_LAB_SERVER_TOKEN  required unless ALLOW_NO_AUTH=1
    MODEL_ID               default google/cellgemma-e4b
    QUANTIZATION           none | bnb-nf4 | bnb-int8; none needs ~24 GB VRAM
    PORT                   default 8000
    BIND                   default 127.0.0.1

Bind to localhost and reach it over an SSH tunnel. Binding to 0.0.0.0 puts a
bearer-token-only service on the open internet, and the token is the only thing
between a stranger and your GPU.
"""

from __future__ import annotations

import hmac
import json
import logging
import os
import re
import signal
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MODEL_ID = os.environ.get("MODEL_ID", "google/cellgemma-e4b")
QUANTIZATION = os.environ.get("QUANTIZATION", "none")
PORT = int(os.environ.get("PORT", "8000"))
BIND = os.environ.get("BIND", "127.0.0.1")
TOKEN = os.environ.get("CELL_LAB_SERVER_TOKEN", "")
ALLOW_NO_AUTH = os.environ.get("ALLOW_NO_AUTH") == "1"
MAX_BODY = 4 * 1024 * 1024
STOP_TOKEN = os.environ.get("STOP_TOKEN", "<|turn>")

TOKEN_RE = re.compile(r"([+-])([A-Za-z0-9][A-Za-z0-9._-]*)")

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
)
log = logging.getLogger("cellgemma")

_lock = threading.Lock()
_model = None
_tokenizer = None
_loaded_at = 0.0


def load() -> None:
    """Load once, at startup, so the first request is not the slow one."""
    global _model, _tokenizer, _loaded_at
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    hf_token = os.environ.get("HF_TOKEN") or os.environ.get(
        "HUGGING_FACE_HUB_TOKEN"
    )
    if not hf_token:
        sys.exit(
            f"{MODEL_ID} is a gated repo. Accept the licence on its model page "
            "and set HF_TOKEN."
        )

    kwargs: dict = {"device_map": "auto", "token": hf_token}
    if QUANTIZATION == "none":
        kwargs["dtype"] = torch.bfloat16
    else:
        from transformers import BitsAndBytesConfig

        if not torch.cuda.is_available():
            sys.exit("bitsandbytes quantization needs an NVIDIA CUDA GPU.")
        if QUANTIZATION == "bnb-nf4":
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
        elif QUANTIZATION == "bnb-int8":
            kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
        else:
            sys.exit(f"unknown QUANTIZATION {QUANTIZATION!r}")

    started = time.monotonic()
    log.info("loading %s (%s)", MODEL_ID, QUANTIZATION)
    _tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, token=hf_token)
    _model = AutoModelForCausalLM.from_pretrained(MODEL_ID, **kwargs)
    _model.eval()
    _loaded_at = time.time()
    log.info("loaded in %.1fs", time.monotonic() - started)
    if torch.cuda.is_available():
        log.info(
            "gpu: %s, %.1f GB",
            torch.cuda.get_device_name(0),
            torch.cuda.get_device_properties(0).total_memory / 1024**3,
        )


def generate(prompt: str, *, seed: int, temperature: float, max_new_tokens: int):
    """One generation. The prompt arrives already wrapped by the dialect."""
    import torch

    with _lock:
        if seed is not None:
            torch.manual_seed(seed)
        inputs = _tokenizer(
            prompt, return_tensors="pt", add_special_tokens=False
        ).to(_model.device)

        eos = [_tokenizer.eos_token_id]
        if STOP_TOKEN:
            stop_id = _tokenizer.convert_tokens_to_ids(STOP_TOKEN)
            if stop_id is not None and stop_id >= 0:
                eos.append(stop_id)

        with torch.no_grad():
            output = _model.generate(
                **inputs,
                do_sample=temperature > 0,
                temperature=temperature if temperature > 0 else None,
                max_new_tokens=max_new_tokens,
                pad_token_id=_tokenizer.pad_token_id,
                eos_token_id=eos,
            )
        generated = output[0, inputs["input_ids"].shape[1] :]
        text = _tokenizer.decode(generated, skip_special_tokens=True).strip()
        return text, int(generated.shape[0])


def split_signs(text: str) -> tuple[list[str], list[str]]:
    """The server's own reading of its output, for the client's cross-check.

    CellLab scores from raw_response, not from these lists. They exist so a
    mismatch between the two is caught instead of scoring something different
    from what this server thought it returned.
    """
    up: list[str] = []
    down: list[str] = []
    seen: set[str] = set()
    for match in TOKEN_RE.finditer(text):
        sign, gene = match.group(1), match.group(2).upper()
        if gene in seen:
            continue
        seen.add(gene)
        (up if sign == "+" else down).append(gene)
    return up, down


class Handler(BaseHTTPRequestHandler):
    server_version = "cellgemma-agent-lab/1"

    def log_message(self, fmt, *args):  # noqa: A003
        log.info("%s - %s", self.address_string(), fmt % args)

    def handle_one_request(self) -> None:
        try:
            super().handle_one_request()
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True

    def _json(self, code: int, payload: dict) -> None:
        body = json.dumps(payload).encode("utf-8")
        try:
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            log.warning(
                "client disconnected before the %s response was sent "
                "(a client-side timeout, or the tunnel dropped)",
                code,
            )

    def _authorized(self) -> bool:
        if ALLOW_NO_AUTH:
            return True
        header = self.headers.get("Authorization", "")
        presented = header[7:] if header.startswith("Bearer ") else header
        return bool(TOKEN) and hmac.compare_digest(presented, TOKEN)

    def do_GET(self) -> None:
        if self.path.rstrip("/") in ("/health", ""):
            self._json(
                200,
                {
                    "ok": _model is not None,
                    "model": MODEL_ID,
                    "quantization": QUANTIZATION,
                    "loaded_at": _loaded_at,
                },
            )
            return
        self._json(404, {"error": "not found"})

    def do_POST(self) -> None:
        if self.path.rstrip("/") != "/predict":
            self._json(404, {"error": "not found"})
            return
        if not self._authorized():
            self._json(401, {"error": "unauthorized"})
            return

        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0 or length > MAX_BODY:
            self._json(413, {"error": f"body must be 1..{MAX_BODY} bytes"})
            return
        try:
            body = json.loads(self.rfile.read(length))
        except json.JSONDecodeError as exc:
            self._json(400, {"error": f"invalid JSON: {exc}"})
            return

        prompt = body.get("formatted_prompt") or ""
        if not isinstance(prompt, str) or not prompt.strip():
            self._json(400, {"error": "formatted_prompt is required"})
            return

        try:
            temperature = float(body.get("temperature", 0.7))
            max_new_tokens = int(body.get("max_new_tokens", 1024))
            seed = body.get("seed")
            seed = int(seed) if seed is not None else None
        except (TypeError, ValueError) as exc:
            self._json(400, {"error": f"bad parameter: {exc}"})
            return
        max_new_tokens = max(1, min(max_new_tokens, 8192))

        started = time.monotonic()
        try:
            text, tokens = generate(
                prompt,
                seed=seed,
                temperature=temperature,
                max_new_tokens=max_new_tokens,
            )
        except Exception as exc:
            log.exception("generation failed")
            self._json(500, {"error": f"{type(exc).__name__}: {exc}"})
            return

        up, down = split_signs(text)
        self._json(
            200,
            {
                "raw_response": text,
                "upregulated_genes": up,
                "downregulated_genes": down,
                "tokens": tokens,
                "elapsed_s": round(time.monotonic() - started, 2),
                "model": MODEL_ID,
                "quantization": QUANTIZATION,
            },
        )


def main() -> int:
    if not TOKEN and not ALLOW_NO_AUTH:
        sys.exit(
            "CELL_LAB_SERVER_TOKEN is not set. Set it, or set ALLOW_NO_AUTH=1 "
            "if this server is bound to localhost and reached over an SSH "
            "tunnel only."
        )
    load()
    server = ThreadingHTTPServer((BIND, PORT), Handler)
    signal.signal(signal.SIGTERM, lambda *_: server.shutdown())
    log.info("listening on %s:%s", BIND, PORT)
    server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
