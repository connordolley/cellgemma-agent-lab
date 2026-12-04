---
name: cell-lab
description: Run a CellGemma in-silico perturbation screen repeatedly and get a reproducible record of which genes the model predicts, and how consistently. Use when asked what transcriptional change the model predicts for a drug, CRISPR knockout or cytokine in a cell context, to check or reproduce someone else's screen, or to turn a literature lead into a pinned, repeatable prediction.
---

# CellGemma Agent Lab

You do the reasoning. CellLab runs the model repeatedly until the runs'
agreement stops changing, reports the gene set a majority of runs predicted,
and writes a record someone else can re-run.

Two interfaces, same behaviour: the `cLab` CLI (one JSON object on stdout,
progress on stderr) or the MCP server (`cLab-mcp`). Use whichever is wired
up. Everything below is the CLI; MCP tool names are in brackets.

## Start here, every time

```bash
cLab doctor          # [doctor]
```

Read `blockers` and `usable_backends`. If neither `hf_local` nor `http_api` is
usable, say so and stop rather than falling back to `fake` and reporting
numbers. `fake` produces plausible output from no model at all; it is for
testing the plumbing and nothing else.

## Running a screen

1. **Write the hypothesis and the refutation first, and declare something
   checkable.** `hypothesis.refutation` must name the result that would count
   against you; an empty one is rejected. Declare at least one
   agreement-shaped prediction, because those are judged on the default path:

   - `hypothesis.min_overlap`: the run-to-run overlap J you predict, e.g. 0.5.
   - `hypothesis.predicted_genes`: signed genes you predict will be in the
     consensus set, e.g. `["+IL6", "-COL1A1"]`. Unsigned symbols are rejected,
     because a gene with no direction is not refutable.

   `expected_direction` and `threshold` are stated in terms of the reversal
   score, which is experimental and off by default, so a manifest declaring
   only those has nothing checked on a normal run. `validate` tells you.
   Both the declaration and the stopping rule are hashed, so neither can be
   moved after you have seen the numbers.

2. **Assemble the inputs.** You need a baseline (the top expressed genes in the
   cell type, most expressed first), a disease signature (genes up and down in
   a case-control comparison, disjoint sets), and the preamble copied verbatim
   from the model repo's prompt template. `cLab hash <file>` [hash_file]
   gives the sha256 a manifest records for a file.

3. **Scaffold it** if you want something runnable now:

   ```bash
   cLab init --perturbation metformin --smiles 'CN(C)C(N)=NC(N)=N' \
     --cell-type 'dermal fibroblast' --disease fibrosis \
     --signature-preset toy-fibrotic --with-control --smoke-test
   ```

   [scaffold_manifest] Read `needs_attention` in the output. It lists every
   field still holding a placeholder. **Do not report a result from a manifest
   with a non-empty `needs_attention` as a finding.** The bundled presets
   [presets] use real gene symbols in a hand-assembled order; they test the
   pipeline and measure nothing.

4. **Validate before spending GPU time.**

   ```bash
   cLab validate manifest.json      # [validate_manifest]
   ```

   Exit code 2 means the manifest was rejected. The error carries `path`,
   `expected` and `fix`: patch that one field and retry rather than rewriting
   the manifest.

5. **Check the control differs in something the model sees.**

   ```bash
   cLab prompt manifest.json | grep prompt_sha256
   cLab prompt control.json  | grep prompt_sha256
   ```

   [render_prompt] Two different hashes mean it is a real control. The
   hypothesis, the lead and the notes never reach the model, so a control that
   changes only those renders the same prompt; `evaluate` refuses that, but
   this tells you before the GPU time is spent.

6. **Run it.**

   ```bash
   cLab evaluate manifest.json --control control.json --record-dir records/
   ```

   [evaluate_manifest] Pass a control, and prefer one that varies the
   **perturbation**:

   ```bash
   cLab init --perturbation metformin --smiles '<lead>' \
     --control-perturbation aspirin --control-smiles '<other>'
   ```

   Then read `control.cross_overlap`, the overlap of every lead run against
   every control run. If it matches each arm's own J
   (`arms_indistinguishable: true`), the model gave the same answer to two
   different drugs, so J is reading prompt stability rather than a response
   to the perturbation, and no result from that pair means anything about the
   drug. This is checkable with no ground truth and no external data, and it
   is the first thing to run on a model you have not validated.

## Reading the result

The loop samples in blocks and after each block computes J, the mean pairwise
Jaccard overlap of the runs' signed top-k genes, with a jackknife confidence
half-width. It stops once that half-width reaches
`stopping.overlap_precision`. `outcome` is:

- `consistent`: J reached that precision at or above `stopping.overlap_min`.
- `inconsistent`: it reached that precision below it.
- `exhausted`: J was not that precise when `max_runs` ran out.

`agreement.gene_set` is G, the signed genes in the top k of a majority of
runs. `agreement.half_width` and `agreement.interval` say how well J is known;
`straddles_overlap_min: true` means the interval spans the threshold, so
report the interval and not the label. `agreement.overlap_by_block` shows the
rule fire.

**J is reported with its `top_k`, and the pair travels together.** J rises
with k and is 1.0 at k >= a run's emitted length, where it says nothing about
the ranking (docs/overlap-sensitivity.md). Never quote `overlap_min` without
its k, and if a warning says `top_k` is close to the run length, raise
`decoding.max_new_tokens` or lower `top_k` rather than reading the number.

**`hypothesis_check` is the declaration, judged part by part.** Each part
carries what was predicted, what was observed and whether it held; `held:
null` means a part could not be evaluated, including a J prediction that lands
inside J's own half-width, which is too close to call. Report the parts, not
just the one word in `against_declared_hypothesis`.

**Read `warnings` first, and repeat anything in it to the user.** It carries
synthetic inputs, a placeholder preamble, runs that failed to parse,
disagreement between runs, outputs that hit the token cap, and a server whose
gene lists contradict its own raw text.

`inconsistent` is a finding about the model in that context, not a reason to
draw more samples. Do not raise `max_runs` and re-run to get a different
answer, and do not lower `top_k` or `overlap_min` to turn an inconsistent
result consistent; that is the thing the hashed stopping rule exists to
prevent.

The claim says only that model M at revision R predicted gene set G for
perturbation P in context C, with run-to-run overlap J, under manifest hash H.
It does not say the perturbation treats or reverses anything. Do not
paraphrase it into an efficacy statement.

### Experimental scoring

`--experimental-scoring` [`experimental_scoring: true`] adds the reversal
score R against the manifest's disease signature, under
`experimental_scoring`. It is off by default because R's sign can flip with
its own weight and ramp parameters on real output
(docs/scoring-sensitivity.md). It never sets the outcome, the stopping point
or the claim. Only under it is `against_declared_hypothesis` anything but
`undecided`. If you report R, report the `scored_with` block and the warning
with it.

## Reproducing someone else's screen

```bash
cLab reproduce records/<id>        # [reproduce_record]
```

This loads their manifest, re-runs it here along with the control arm the
record carried, and compares. If their manifest hash differs from yours, the
experiments differ — quantization and token cap are part of the hash, so a
4-bit run and a bfloat16 run are not the same screen.

Read what a replay does and does not test. The seed base is in the manifest, so
on the same hardware a replay returns the same numbers exactly. That is
evidence the harness is deterministic, not confirmation: the same seeds cannot
move J or G. `gene_set_jaccard` compares the replay's consensus set with the
original's. To test whether an inconsistent result holds, change the seed
base, which changes the manifest and so the run set id.

A replay writes beside the record it replays, under `replays/<timestamp>/`,
because the record directory is keyed on the manifest hash and a replay would
otherwise land on top of the original. `--on-exists refuse` stops instead;
`--on-exists overwrite` replaces it, which is almost never what you want.

You can check their arithmetic with no GPU at all: a record stores every raw
model output, and overlap, gene set and any experimental score are recomputed
from those rather than taken on trust.

## Things not to do

- Do not report `fake` backend numbers as results.
- Do not invent a preamble. The prompt builder raises without one, which is
  deliberate: a wrong wrapper means the model never sees its trained format.
- Do not fill a baseline or signature from memory. Use a pinned atlas query or
  a real case-control comparison, and record its file hash.
- Do not raise thresholds or run counts after seeing a result, and do not
  touch `top_k` after seeing J.
- Do not report a result from a lead and control whose arms are
  indistinguishable: the model did not respond to what was varied.
- Do not turn on experimental scoring after seeing a result and report R as
  if it had been planned.
- Do not describe a prediction as a finding, a treatment, or medical advice.
