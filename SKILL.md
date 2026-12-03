---
name: cell-lab
description: Run a CellGemma in-silico perturbation screen and get a scored, reproducible result. Use when asked to test whether a drug, CRISPR knockout or cytokine reverses a disease transcriptional signature, to check or reproduce someone else's screen, or to turn a literature lead into a quantitative prediction.
---

# CellGemma Agent Lab

You do the reasoning. CellLab runs the model repeatedly, scores each run,
checks whether the runs agree, and writes a record someone else can re-run.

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

1. **Write the hypothesis and the refutation first.** `hypothesis.refutation`
   must name the result that would count against you. A manifest with an empty
   one is rejected. This is not a formality: the stopping rule and the
   stability thresholds are hashed into the manifest, so they cannot be moved
   after you have seen the numbers.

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

   [evaluate_manifest] Always pass a control. Without one you cannot tell a
   real effect from a score any input would have earned.

## Reading the result

`outcome` is `separated` (cleared the control), `null` (did not), `unstable`
(the runs disagreed), `exhausted` (hit the run cap without settling) or
`unscored`.

**Read `warnings` before the score, and repeat anything in it to the user.** It
carries synthetic inputs, a placeholder preamble, runs that failed to parse,
disagreement between runs, outputs that hit the token cap, and a server whose
gene lists contradict its own raw text.

`unstable` is a finding about the cell context, not a reason to draw more
samples. Do not raise `max_runs` and re-run to get a different answer; that is
the thing the hashed stopping rule exists to prevent.

A high reversal score means the model predicted a transcriptional direction in
one cell context. It is not evidence of efficacy and not a treatment claim.
Report it as a prediction, with the control alongside it.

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
evidence the harness is deterministic. It is not evidence the spread was a
fluke, and it is not confirmation: the same seeds cannot move the spread. To
test whether an unstable result holds, change the seed base, which changes the
manifest and so the run set id.

A replay writes beside the record it replays, under `replays/<timestamp>/`,
because the record directory is keyed on the manifest hash and a replay would
otherwise land on top of the original. `--on-exists refuse` stops instead;
`--on-exists overwrite` replaces it, which is almost never what you want.

You can check their arithmetic with no GPU at all: a record stores every raw
model output, and the scores are recomputed from those rather than taken on
trust.

## Things not to do

- Do not report `fake` backend numbers as results.
- Do not invent a preamble. The prompt builder raises without one, which is
  deliberate: a wrong wrapper means the model never sees its trained format.
- Do not fill a baseline or signature from memory. Use a pinned atlas query or
  a real case-control comparison, and record its file hash.
- Do not raise thresholds or run counts after seeing a score.
- Do not describe a prediction as a finding, a treatment, or medical advice.
