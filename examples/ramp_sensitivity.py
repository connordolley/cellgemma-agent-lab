"""Does the reversal score depend on how emission order becomes magnitude?

Scores the committed real CellGemma output (tests/fixtures/
cellgemma_e4b_real_output.json) under four scoring blocks: weight exponent 0
or 1, crossed with a linear or exponential ramp. Then repeats over random
signatures drawn against the same real ranking, because a handful of fixed
signatures can agree by construction (see docs/scoring-sensitivity.md).

    PYTHONPATH=src python examples/ramp_sensitivity.py

Prints one JSON object. Deterministic: the random draws are seeded.
"""

from __future__ import annotations

import json
import random
import statistics
import sys
from pathlib import Path

from cell_lab import ScoringSpec, presets, reversal_score
from cell_lab.parse import parse_prediction

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "cellgemma_e4b_real_output.json"

CONFIGS = {
    "w0-linear": ScoringSpec(weight=0.0, ramp="linear"),
    "w1-linear": ScoringSpec(weight=1.0, ramp="linear"),
    "w0-exp": ScoringSpec(weight=0.0, ramp="exponential", half_life=0.25),
    "w1-exp": ScoringSpec(weight=1.0, ramp="exponential", half_life=0.25),
    "w1-exp-steep": ScoringSpec(weight=1.0, ramp="exponential", half_life=0.10),
}
BASELINE = "w1-linear"


def main(draws: int = 10_000, seed: int = 0) -> dict:
    prediction = parse_prediction(json.loads(FIXTURE.read_text(encoding="utf-8"))["raw_response"])

    fixed = {}
    for name in ("toy-fibrotic", "toy-inflammatory"):
        sig = presets.disease_signature(name)
        fixed[name] = {
            "hits_up": [g for g in sig.up if g in prediction.genes],
            "hits_down": [g for g in sig.down if g in prediction.genes],
            "R": {
                k: round(reversal_score(prediction, sig.up, sig.down, scoring=s), 6)
                for k, s in CONFIGS.items()
            },
        }

    # Random signatures of the toy-fibrotic shape (25 up, 12 down), drawn from
    # a universe of the 128 emitted genes plus 372 that were not emitted, so
    # about a quarter of signature genes land in the ranking.
    rng = random.Random(seed)
    absent = [f"ABSENT{i:03d}" for i in range(372)]
    universe = list(prediction.genes) + absent
    deltas: dict[str, list[float]] = {k: [] for k in CONFIGS if k != BASELINE}
    flips = {k: 0 for k in deltas}
    firm_flips = {k: 0 for k in deltas}
    firm = 0
    scored = 0
    for _ in range(draws):
        genes = rng.sample(universe, 37)
        up, down = genes[:25], genes[25:]
        base = reversal_score(prediction, up, down, scoring=CONFIGS[BASELINE])
        if base == 0.0:
            continue
        scored += 1
        firm += abs(base) >= 0.1
        for k in deltas:
            r = reversal_score(prediction, up, down, scoring=CONFIGS[k])
            deltas[k].append(abs(r - base))
            if (r > 0) != (base > 0):
                flips[k] += 1
                if abs(base) >= 0.1:
                    firm_flips[k] += 1

    def describe(values: list[float], flipped: int, firm_flipped: int) -> dict:
        ordered = sorted(values)
        return {
            "mean_abs_delta": round(statistics.fmean(values), 4),
            "p95_abs_delta": round(ordered[int(0.95 * (len(ordered) - 1))], 4),
            "max_abs_delta": round(ordered[-1], 4),
            "share_abs_delta_over_0.05": round(sum(v > 0.05 for v in values) / len(values), 4),
            "sign_flips": flipped,
            "sign_flips_where_baseline_abs_R_at_least_0.1": firm_flipped,
        }

    return {
        "fixture": str(FIXTURE.relative_to(ROOT)).replace("\\", "/"),
        "genes_in_ranking": len(prediction),
        "configs": {k: vars(s) for k, s in CONFIGS.items()},
        "fixed_signatures": fixed,
        "random_signatures": {
            "draws": draws,
            "seed": seed,
            "scored": scored,
            "baseline_abs_R_at_least_0.1": firm,
            "baseline": BASELINE,
            "vs_baseline": {
                k: describe(deltas[k], flips[k], firm_flips[k]) for k in deltas
            },
        },
    }


if __name__ == "__main__":
    json.dump(main(), sys.stdout, indent=2)
    sys.stdout.write("\n")
