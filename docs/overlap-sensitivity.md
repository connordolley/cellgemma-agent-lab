# Overlap sensitivity: top_k, and what "settled" measures

**Result: `top_k` and `overlap_min` are a coupled pair, and a threshold is
meaningless without the k it was set for.** Moving k from 10 to 100 flips the
verdict at `overlap_min` 0.40 from inconsistent to consistent on the same
runs. At k greater than or equal to a run's emitted length, J is 1.0 by
construction, whatever the ranking.

Removing the weight exponent and the ramp from the decision path installed a
new parameter in it. This is the same check run on that parameter.

Reproduce with `PYTHONPATH=src python examples/overlap_sensitivity.py`
(deterministic, seeded). `tests/test_core.py` pins the direction of the effect
and the saturation at k = run length.

## Method, and its limit

J is a between-run quantity, and **only one real CellGemma response is
committed**, so real run-to-run variation cannot be measured here. The sweep
runs instead on reorderings of that real response: its real 128 genes, their
real signs, re-ranked with seeded noise at four strengths.

That makes every simulated run hold the identical gene set, which is the
regime where k matters most and where the saturation below is sharpest. Two
genuine runs would differ in membership as well as order, so real J at large k
would be below 1.0 while still inflated. **The shape is demonstrated; the real
numbers are unmeasured.** Nothing here is a measurement of CellGemma's
run-to-run agreement.

## J against k

Eight runs per strength, `overlap_min` 0.40. The real run emitted 128 genes.

| Re-ranking noise | k=10 | k=25 | k=50 | k=100 | k=128 | k=200 | Verdict stable across k |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.05 (nearly repeats) | 0.829 | 0.926 | 0.960 | 0.980 | 1.000 | 1.000 | yes |
| 0.2 | 0.425 | 0.735 | 0.838 | 0.901 | 1.000 | 1.000 | yes |
| 1.0 | 0.163 | 0.275 | 0.414 | 0.722 | 1.000 | 1.000 | **no** |
| 4.0 (re-ranks freely) | 0.063 | 0.121 | 0.251 | 0.649 | 1.000 | 1.000 | **no** |

Verdicts at `overlap_min` 0.40:

| Re-ranking noise | k=10 | k=25 | k=50 | k=100 |
| --- | --- | --- | --- | --- |
| 1.0 | inconsistent | inconsistent | **consistent** | **consistent** |
| 4.0 | inconsistent | inconsistent | inconsistent | **consistent** |

Three facts fall out, and two of them are the opposite of what one might
expect by analogy with a random-gene-list baseline:

- **J rises with k; it does not fall.** The intuition that a larger k samples
  more of the tail and so agrees less is wrong here. k is a prefix of one
  shared vocabulary: as k grows, the two prefixes converge on the same set.
- **k = all is the degenerate end, not k small.** At k >= the run length,
  every pair of runs holds the same genes, so J = 1.0 and the ranking is
  invisible. A "use the whole list" default would report perfect agreement
  for a model that re-ranks at random. k must stay well below a run's length.
- **The default pairing is uncomfortably close to that end.** `top_k` 100
  against a 128-gene run is k/length 0.78, where J was 0.649 even at noise
  4.0. With `decoding.max_new_tokens` 1024 a run yields roughly 478 genes, so
  k/length is about 0.21; the 256-token runs that produced the fixture are the
  bad case. `validate` now says so, and `evaluate` warns when the shortest run
  emitted no more genes than k.

**Consequence.** `overlap_min` is only interpretable alongside its `top_k`,
and both only alongside the run length that `decoding.max_new_tokens` sets.
All three are hashed into the manifest, and `agreement.judged_by` carries
`top_k` beside `overlap_min` in every result, so a threshold never travels
without its k. Hashing makes a choice reproducible, not justified: the k to
use on real output is still unmeasured.

## What "settled" measures

The first version of the stopping rule compared J between consecutive blocks
and stopped when it moved less than a tolerance. That reads the estimator, not
the model: J is a mean over n(n-1)/2 pairs, so its block-to-block increment
shrinks as n grows whatever the model does, and the rule fires eventually even
for a maximally inconsistent one. At noise 4.0 above, J moves from 0.651 at
n=4 to 0.649 at n=8 — a change of 0.002, well inside any sane tolerance, for
runs that agree barely more than a third of the time at k=25.

Sampling now stops on precision: a **jackknife** 95% confidence half-width for
J, `stopping.overlap_precision`. `agreement.half_width` and
`agreement.interval` are in every result, and `straddles_overlap_min` flags a J
whose interval spans the threshold, where consistent or inconsistent is a
label the runs do not resolve.

A bootstrap over runs was measured and rejected. Resampling runs with
replacement duplicates them, and a run paired with its own copy scores J = 1.0,
so the bootstrap distribution centres above J:

| Setting | J | Jackknife half-width | Bootstrap half-width | Bootstrap mean | Upward bias |
| --- | --- | --- | --- | --- | --- |
| noise 0.2, n=4 | 0.902 | 0.031 | 0.030 | 0.926 | +0.024 |
| noise 1.0, n=4 | 0.705 | 0.069 | 0.086 | 0.778 | +0.073 |
| noise 1.0, n=16 | 0.726 | 0.013 | 0.016 | 0.743 | +0.017 |
| noise 4.0, n=4 | 0.651 | 0.046 | 0.098 | 0.737 | +0.086 |
| noise 4.0, n=16 | 0.650 | 0.008 | 0.017 | 0.671 | +0.021 |

The bias is largest exactly where the decision is hardest, on few and noisy
runs. The jackknife is also deterministic, so it needs no seed and adds no
hashed parameter, and a replay recomputes the same interval from the stored
runs.

Both half-widths shrink with n, which is the point: that is the behaviour the
old rule mistook for the model settling down.

## What this does and does not show

- It shows that the verdict depends on `top_k`, that J saturates at k = run
  length, and that a block-to-block delta is not evidence of convergence.
- It does not show what J is for real CellGemma runs at any k, because one
  committed response cannot give a between-run number. `overlap_min` 0.40,
  `top_k` 100 and `overlap_precision` 0.05 remain placeholders to measure on
  your own hardware, and the README says so.
- The reorderings hold the gene set fixed, so they overstate J at large k and
  say nothing about how often the real model drops a gene entirely.
