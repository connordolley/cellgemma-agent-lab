"""Does the consistent/inconsistent verdict depend on top_k?

The same question asked of the ramp in ``ramp_sensitivity.py``, asked of J's
own free parameter. J needs at least two runs, and only one real CellGemma
response is committed, so this cannot be run on real run-to-run variation. It
is run instead on reorderings of the real output: the real 128 genes, their
real signs, re-ranked with controlled noise. That holds the emitted gene set
fixed across runs, which is exactly the regime where k matters most, and the
limitation is stated in docs/overlap-sensitivity.md.

Also compares the jackknife confidence half-width used for stopping with a
bootstrap over runs, which is biased upward because a resampled run paired
with its own copy scores 1.0.

    PYTHONPATH=src python examples/overlap_sensitivity.py

Prints one JSON object. Deterministic: every draw is seeded.
"""

from __future__ import annotations

import json
import random
import statistics
import sys
from pathlib import Path

from cell_lab.agreement import jackknife_half_width, mean_pairwise_overlap
from cell_lab.parse import Prediction, parse_prediction

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "cellgemma_e4b_real_output.json"

#: How much the ranking is shuffled between runs. 0.05 is a model that nearly
#: repeats itself; 4.0 is one that re-ranks almost freely.
STRENGTHS = (0.05, 0.2, 1.0, 4.0)
KS = (10, 25, 50, 100, 128, 200)
OVERLAP_MIN = 0.40


def reorder(prediction: Prediction, strength: float, seed: int) -> Prediction:
    """The same genes and signs, re-ranked with seeded noise."""
    rng = random.Random(seed)
    n = len(prediction.genes)
    order = [i for _, i in sorted((i + rng.random() * strength * n, i) for i in range(n))]
    tokens = [
        ("+" if prediction.signs[i] > 0 else "-") + prediction.genes[i] for i in order
    ]
    return parse_prediction(" ".join(tokens))


def bootstrap_half_width(
    runs: list[Prediction], k: int, draws: int = 400, seed: int = 0
) -> tuple[float, float]:
    """Bootstrap over runs: half-width, and the mean it centres on."""
    rng = random.Random(seed)
    values = []
    for _ in range(draws):
        sample = [runs[rng.randrange(len(runs))] for _ in range(len(runs))]
        values.append(mean_pairwise_overlap(sample, k=k))
    values.sort()
    low = values[int(0.025 * (draws - 1))]
    high = values[int(0.975 * (draws - 1))]
    return (high - low) / 2, statistics.fmean(values)


def main(runs_per_setting: int = 8) -> dict:
    raw = json.loads(FIXTURE.read_text(encoding="utf-8"))["raw_response"]
    prediction = parse_prediction(raw)
    length = len(prediction)

    by_strength = {}
    for strength in STRENGTHS:
        runs = [reorder(prediction, strength, seed) for seed in range(runs_per_setting)]
        row = {}
        for k in KS:
            j = mean_pairwise_overlap(runs, k=k)
            row[str(k)] = {
                "J": round(j, 4),
                "k_over_run_length": round(k / length, 2),
                "verdict_at_0.40": "consistent" if j >= OVERLAP_MIN else "inconsistent",
                "half_width": None
                if (hw := jackknife_half_width(runs, k=k)) is None
                else round(hw, 4),
            }
        verdicts = {row[str(k)]["verdict_at_0.40"] for k in KS}
        by_strength[str(strength)] = {
            "J_by_k": row,
            "verdict_is_stable_across_k": len(verdicts) == 1,
        }

    estimators = {}
    for strength in (0.2, 1.0, 4.0):
        for n in (4, 8, 16):
            runs = [reorder(prediction, strength, seed) for seed in range(n)]
            j = mean_pairwise_overlap(runs, k=100)
            boot_hw, boot_mean = bootstrap_half_width(runs, k=100)
            estimators[f"strength {strength}, n={n}"] = {
                "J": round(j, 4),
                "jackknife_half_width": round(jackknife_half_width(runs, k=100), 4),
                "bootstrap_half_width": round(boot_hw, 4),
                "bootstrap_mean": round(boot_mean, 4),
                "bootstrap_upward_bias": round(boot_mean - j, 4),
            }

    return {
        "fixture": str(FIXTURE.relative_to(ROOT)).replace("\\", "/"),
        "genes_in_real_run": length,
        "method": (
            "Reorderings of one real CellGemma response, not independent real "
            "runs: only one real response is committed. The emitted gene set "
            "is therefore identical across runs, which is why J reaches 1.0 "
            "at k >= the run length."
        ),
        "runs_per_setting": runs_per_setting,
        "overlap_min_tested": OVERLAP_MIN,
        "top_k_sweep": by_strength,
        "estimators_at_k_100": estimators,
    }


if __name__ == "__main__":
    json.dump(main(), sys.stdout, indent=2)
    sys.stdout.write("\n")
