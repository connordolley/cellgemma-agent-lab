"""A stub runner, so the loop and the scoring can be tested without a GPU.

Emits a seed-driven gene list with controllable jitter, enough to exercise the
adaptive loop, the stability test and the control comparison.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from .base import Completion


@dataclass
class FakeRunner:
    """Deterministic given a seed.

    ``up_genes`` and ``down_genes`` are the genes it tends to move, and
    ``jitter`` is how much the ordering is shuffled between runs: 0.0 makes
    every run identical, 1.0 makes the ranking essentially random.
    """

    up_genes: tuple[str, ...] = ()
    down_genes: tuple[str, ...] = ()
    filler: tuple[str, ...] = ()
    jitter: float = 0.1
    length: int = 50
    name: str = "fake"
    calls: list[int] = field(default_factory=list)

    def generate(
        self, prompt: str, *, seed: int, temperature: float, max_new_tokens: int
    ) -> Completion:
        self.calls.append(seed)
        rng = random.Random(seed)

        tokens = [f"+{g}" for g in self.up_genes] + [f"-{g}" for g in self.down_genes]
        for gene in self.filler:
            tokens.append(f"{rng.choice('+-')}{gene}")

        keyed = [(i + rng.random() * self.jitter * len(tokens), t) for i, t in enumerate(tokens)]
        keyed.sort()
        ordered = [t for _, t in keyed][: self.length]

        return Completion(
            text=" ".join(ordered),
            seed=seed,
            tokens=len(ordered),
            backend=self.name,
        )

    def describe(self) -> dict[str, str]:
        return {"backend": "fake", "jitter": str(self.jitter)}
