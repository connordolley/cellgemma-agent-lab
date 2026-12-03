"""Run CellGemma locally through Transformers.

torch and transformers are imported lazily so the package works without them.
Needs about 8 GB of VRAM at 4-bit (NVIDIA only) or 24 GB for bfloat16. Decode
time, not fit, is usually the constraint. Quantization is recorded in the
manifest because a 4-bit run is a different experiment, not a cheaper one.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from .base import Completion


@dataclass
class HFLocalRunner:
    """Transformers on the host's own GPU (or CPU, slowly)."""

    repo: str = "google/cellgemma-e4b"
    revision: str | None = None
    device_map: str = "auto"
    dtype: str = "bfloat16"
    quantization: str = "none"
    #: Supplied by the manifest's dialect, which owns the format. Empty means
    #: stop on the tokenizer's eos alone.
    stop_token: str = ""
    add_special_tokens: bool = False
    name: str = "hf_local"
    _model: Any = field(default=None, repr=False)
    _tokenizer: Any = field(default=None, repr=False)

    def load(self) -> None:
        if self._model is not None:
            return
        import os  # noqa: PLC0415
        import torch  # noqa: PLC0415 - deliberately lazy
        from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415

        token = os.environ.get("HF_TOKEN") or os.environ.get(
            "HUGGING_FACE_HUB_TOKEN"
        )
        if token is None and self.repo.startswith("google/cellgemma"):
            raise RuntimeError(
                f"{self.repo} is a gated Hugging Face repo. Accept the licence "
                "on the model page and set HF_TOKEN, or point the http_api "
                "backend at a server that already holds the weights."
            )

        kwargs: dict[str, Any] = {
            "dtype": getattr(torch, self.dtype),
            "device_map": self.device_map,
        }
        if token:
            kwargs["token"] = token
        if self.revision:
            kwargs["revision"] = self.revision

        if self.quantization.startswith("bnb"):
            if not torch.cuda.is_available():
                raise RuntimeError(
                    f"quantization {self.quantization!r} uses bitsandbytes, which "
                    "needs an NVIDIA CUDA GPU, and none is visible. Serve a GGUF "
                    "build through Ollama or LM Studio and use the openai_compat "
                    "backend, or call a remote server with http_api."
                )
            from transformers import BitsAndBytesConfig  # noqa: PLC0415

            if self.quantization == "bnb-nf4":
                kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=torch.bfloat16,
                )
            elif self.quantization == "bnb-int8":
                kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
            else:
                raise ValueError(f"unknown quantization {self.quantization!r}")

        self._tokenizer = AutoTokenizer.from_pretrained(
            self.repo, revision=self.revision, token=token
        )
        self._model = AutoModelForCausalLM.from_pretrained(self.repo, **kwargs)

    def generate(
        self, prompt: str, *, seed: int, temperature: float, max_new_tokens: int
    ) -> Completion:
        import torch  # noqa: PLC0415

        self.load()
        torch.manual_seed(seed)

        inputs = self._tokenizer(
            prompt, return_tensors="pt", add_special_tokens=self.add_special_tokens
        ).to(self._model.device)

        eos = [self._tokenizer.eos_token_id]
        if self.stop_token:
            turn_id = self._tokenizer.convert_tokens_to_ids(self.stop_token)
            if turn_id is not None and turn_id >= 0:
                eos.append(turn_id)

        started = time.monotonic()
        with torch.no_grad():
            output = self._model.generate(
                **inputs,
                do_sample=temperature > 0,
                temperature=temperature,
                max_new_tokens=max_new_tokens,
                pad_token_id=self._tokenizer.pad_token_id,
                eos_token_id=eos,
            )
        generated = output[0][inputs["input_ids"].shape[-1] :]
        text = self._tokenizer.decode(generated, skip_special_tokens=True)

        return Completion(
            text=text,
            seed=seed,
            elapsed_s=time.monotonic() - started,
            tokens=int(generated.shape[-1]),
            backend=f"{self.name}:{self.repo}",
        )

    def describe(self) -> dict[str, str]:
        info = {
            "backend": self.name,
            "repo": self.repo,
            "dtype": self.dtype,
            "quantization": self.quantization,
        }
        try:  # pragma: no cover - depends on the host
            import torch
            import transformers

            info["torch"] = torch.__version__
            info["transformers"] = transformers.__version__
            info["cuda"] = torch.version.cuda or ""
            if torch.cuda.is_available():
                info["device"] = torch.cuda.get_device_name(0)
        except Exception:
            pass
        return info
