# Scoring sensitivity: weight exponent and ramp shape

**Result: R does not hold.** On the committed real output, the weight
exponent and the ramp shape move the reversal score enough to flip its sign.
That is why both are in the manifest's `scoring` block and its hash, and why
R is now experimental.

## Consequence: R decides nothing

This finding is the stated reason the reversal score is opt-in
(`--experimental-scoring`, or `evaluate(..., experimental_scoring=True)`) and
descriptive only (manifest schema 7, result schema 2, claim schema 2):

- **The stopping rule reads J, not R.** Previously the loop stopped on the
  interquartile range of R, which inherited the ramp problem: change the
  ramp, and a screen could stop at a different run count. It now stops when
  J, the mean pairwise Jaccard overlap of the runs' signed top-k genes, moves
  by no more than `stopping.overlap_tolerance` between blocks. J reads only
  which genes each run put at the top and in which direction, so the weight,
  ramp and signature cannot move it. `tests/test_core.py` checks that three
  scoring blocks give an identical run count and overlap history.
- **The outcome is `consistent`, `inconsistent` or `exhausted`.** It used to
  be `separated` or `null` against a control's R band, a framing one step
  from efficacy, built on a number whose sign was not robust.
- **Claims carry no R.** A claim states that model M at revision R predicted
  gene set G for perturbation P in context C, with overlap J, under manifest
  hash H.

The scoring code is kept, not deleted, so this result stays reproducible and
so a future decoder or real magnitudes (see the end of this document) can be
tested against it.

Reproduce with `PYTHONPATH=src python examples/ramp_sensitivity.py`
(deterministic, seeded). `tests/test_scoring.py` pins the fixed-signature
values below.

## What was varied

CellGemma emits an order, not magnitudes, so position stands in for magnitude
before scoring. Two free parameters enter R from there:

| Parameter | Values tested | What it does |
| --- | --- | --- |
| `weight` | 0.0, 1.0 | Exponent on each gene's magnitude in the KS running sum. 0 is unweighted KS; 1 is GSEA-style |
| `ramp` | `linear`; `exponential` with `half_life` 0.25 and 0.10 | Position → magnitude. Linear: 1 down to 1/n. Exponential: halves every `half_life` of the list |

Before this change, `weight` was a keyword default of 1.0 and the ramp was
hard-coded as linear; neither appeared in the manifest.

## Input

`tests/fixtures/cellgemma_e4b_real_output.json`: one response from
`google/cellgemma-e4b`, bfloat16, L4, `max_new_tokens` 256, giving 128 genes
(64 up, 64 down, strictly alternating).

## Fixed signatures: identical, for a structural reason

| Signature | Hits in ranking | w0 linear | w1 linear | w0 exp | w1 exp | w1 exp (hl 0.10) |
| --- | --- | --- | --- | --- | --- | --- |
| `toy-fibrotic` | 0 up, 2 down | −0.3571 | −0.3571 | −0.3571 | −0.3571 | −0.3571 |
| `toy-inflammatory` | 6 up, 0 down | +0.3975 | +0.3975 | +0.3975 | +0.3975 | +0.4060 |

This agreement is not evidence of robustness. With few hits, all on one side,
the KS extreme falls just before the first hit or just after the last. At
those points the normalized hit mass is 0 or 1 whatever the weights, so any
monotone weighting gives the same R. The bundled signatures are also
synthetic. A check that could only pass is not a check, so the same ranking
was scored against random signatures as well.

## Random signatures: R moves, and can flip sign

10,000 signatures of the `toy-fibrotic` shape (25 up, 12 down), drawn from the
128 emitted genes plus 372 absent ones, so about a quarter of signature genes
land in the ranking. Baseline is the previous behaviour, `weight` 1.0 with a
linear ramp. 7,401 draws had |R| ≥ 0.1 at baseline.

| Compared with w1 linear | mean \|ΔR\| | p95 \|ΔR\| | max \|ΔR\| | share \|ΔR\| > 0.05 | sign flips | flips where \|R\| ≥ 0.1 |
| --- | --- | --- | --- | --- | --- | --- |
| w0, linear | 0.107 | 0.339 | 0.795 | 65% | 991 | 247 |
| w0, exponential 0.25 | 0.107 | 0.339 | 0.795 | 65% | 991 | 247 |
| w1, exponential 0.25 | 0.052 | 0.279 | 0.602 | 27% | 493 | 61 |
| w1, exponential 0.10 | 0.177 | 0.463 | 1.016 | 83% | 1,367 | 417 |

A concrete case from the real output: up = ADGRL4, GANAB, TRAF1, WASF2; down =
MSTO1, DUSP10, PHLDA1, LPXN. R = −0.339 at `weight` 0 and +0.310 at `weight` 1.

Two exact facts fall out:

- **At `weight` 0 the ramp cannot matter.** Both ramps are monotone, so they
  give the same order, and unweighted KS reads only the order. The w0 rows
  are identical by construction.
- **At `weight` 1 the ramp matters as much as the exponent does.** A steep
  exponential ramp moves R further than dropping the weights entirely.

## What this does and does not show

- It shows the scoring function's sensitivity on a real CellGemma ranking.
  It does not show sensitivity of any biological conclusion, because the
  signatures are synthetic or random.
- **Outcome was not tested.** `outcome` needs a spread over several runs and
  a control arm, and the fixture is one run. The sign flips above are the
  closest proxy available. A screen whose median sits within about 0.1 to 0.3
  of zero could plausibly change outcome under a different scoring block.
- The old R-based stability threshold (`stable_iqr_max`) was chosen under
  w1 linear and was never re-derived for other settings. It has been removed
  along with the rule that used it; the overlap thresholds that replaced it
  do not depend on the scoring block.

## The decoder question

`model.decoder` and `decoder_sha256` were hashed and written into provenance,
but no code path ran a decoder. They have been removed. A reader seeing a
pinned decoder sha would reasonably conclude that a decoding stage ran.

The check does not support the argument that magnitudes are irrelevant, so a
decoder would not be a no-op. Real log-fold-changes would replace the ramp,
and this analysis shows the ramp can move R by tenths. If a decoding stage is
built, it should arrive as `Prediction.weights` from a dialect or runner, with
its own pinned identity added to the manifest at that point. It should be
re-checked with this script before its numbers are compared with order-only
results.
