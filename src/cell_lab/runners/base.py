"""The runner interface: one prompt in, one raw completion out.

Everything expensive lives behind this, so the loop, the scoring and the record
never learn what hardware answered.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable


@dataclass(frozen=True)
class Completion:
    """One raw model output, kept exactly as it came back."""

    text: str
    seed: int
    elapsed_s: float = 0.0
    tokens: int = 0
    backend: str = ""
    extra: dict[str, str] = field(default_factory=dict)


@runtime_checkable
class Runner(Protocol):
    """Anything that can turn a prompt into a completion."""

    name: str

    def generate(
        self, prompt: str, *, seed: int, temperature: float, max_new_tokens: int
    ) -> Completion: ...

    def describe(self) -> dict[str, str]:
        """Version and hardware facts to pin into the record."""
        ...
