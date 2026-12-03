# CellGemma Agent Lab

CellLab runs [CellGemma](https://huggingface.co/google/cellgemma-e4b)
perturbation predictions repeatedly from a single pinned description of an
experiment, scores how strongly the predicted transcriptional change opposes a
disease signature, checks whether the runs agree with each other, and writes a
record anyone else can re-run.

It is a library and a command line tool. It does no reasoning, you or an
agent harness such as Claude Code decide what to test and write it down as a
manifest. CellLab executes that manifest and reports what came back.

- Command: `cLab`
- Import package: `cell_lab`
- Distribution: `cellgemma-agent-lab`

## Why use CellLab?

Because a single CellGemma run is not a result. Generation is sampled, so the
same prompt gives a different ranked gene list each time, and the ranking is
what the score reads. One run tells you nothing about whether the effect is
real or an artifact of that draw. CellLab draws repeatedly until the median
score settles or the runs are shown to disagree, and reports which of those
happened.

Everything that changes the answer goes in a **manifest**: the perturbation,
the cell context, the disease signature, the model revision, the quantization,
the decoding parameters, the number of runs, and the thresholds the result will
be judged against. The manifest is hashed, and the first 16 characters of that
hash are the run set id.

That is what makes an independent result checkable. If someone publishes a
screen and you cannot tell whether they ran it 1 time or 400, at what
quantization, against which baseline, with what stopping rule, you cannot
disagree with them on anything but vibes. With a manifest you can:

- **Re-run their exact experiment.** `cLab reproduce <record>` loads their
  manifest, runs it again on your hardware along with the control arm the
  record carried, and compares including whether the two runs were even
  formatted the same way. The replay is written beside the original, never over
  it, and it tells you that a fixed seed base makes agreement exact, so a
  replay checks the harness rather than re-testing the spread.
- **See when two results are not comparable.** Change the quantization or the
  token cap and the hash changes, so a 4-bit run and a bfloat16 run can never
  be mistaken for each other.
- **Check their arithmetic without a GPU.** A record stores every raw model
  output, and the scores are recomputed from those outputs rather than taken on
  trust. Verifying the scoring is free; only the generation needs hardware.
- **Catch a moved goalpost.** The stopping rule and the stability thresholds
  live in the manifest and are hashed with it, so they are fixed before the
  first run rather than chosen after seeing the numbers.
- **Trust the nulls.** Every evaluated manifest produces a result, including
  the ones that found nothing, so a collection of records shows what was tried
  and not only what worked.
- **Know when the control was no control.** A manifest that differs only in
  its hypothesis sends the model identical bytes, because the hypothesis never
  reaches it so with the same seeds it returns identical runs and agrees
  with the lead perfectly. `evaluate` refuses that pairing rather than
  reporting the agreement.

Nothing about the format is specific to this tool: it is JSON with a published
schema (`cLab schema result|claim|progress`).

## What it does

**The verbs.** Each writes exactly one JSON object to stdout and nothing else,
so any harness can shell out to it without an SDK. Progress goes to stderr.

| Verb | Purpose |
| --- | --- |
| `doctor` | Check this machine: GPU and VRAM, packages, `HF_TOKEN`, endpoint reachability |
| `presets` | List the bundled synthetic baselines and signatures |
| `dialects` | List the model input/output formats available |
| `init` | Scaffold a valid manifest from a few arguments, and optionally smoke-test it |
| `hash` | sha256 of a file, for a manifest's `sha256` field |
| `validate` | Check a manifest and print its hash, in milliseconds, before spending GPU time |
| `evaluate` | Run it, score it, record it |
| `probe` | Send a raw prompt and show what came back, for debugging |
| `prompt` | Print the prompt a manifest renders, and its hash |
| `reproduce` | Re-run an existing record and compare against it |
| `schema` | JSON Schema for `result`, `claim` or `progress` |

Exit codes: `0` succeeded, `2` the manifest was rejected, `3` the backend
failed. A weak or null result still exits `0`; read `outcome` and `warnings`.

An exit-2 error is machine-readable, so a caller can patch one field and retry
instead of rewriting the manifest:

```json
{"ok": false, "error": "manifest",
 "detail": "hypothesis.refutation must not be empty: ...",
 "path": "hypothesis.refutation",
 "expected": "a non-empty string: the result that would refute you",
 "got": "",
 "fix": "Name the outcome that would count against the hypothesis, ..."}
```

**What comes back.** `outcome` is one of `separated` (the effect cleared the
control), `null` (it did not), `unstable` (the runs disagreed), `exhausted`
(the run cap was reached without settling) or `unscored`. With it: the median
reversal score in [-1, 1] where positive means reversal, the spread across
runs, the top-gene overlap between runs, the thresholds used, per-run detail,
and a comparison against the hypothesis the manifest declared beforehand.

`warnings` carries whatever argues against the headline number runs that
failed to parse, disagreement between runs, outputs that hit the token cap, a
server whose gene lists contradict its own raw text. Read it before the score.

**Which format the model speaks.** A *dialect* owns one model class's prompt
template and output parsing, and nothing outside `cell_lab/dialects/` knows
what a prompt looks like there is a test asserting that. Two ship:

| Dialect | Input | Output |
| --- | --- | --- |
| `cellgemma-e4b/1` | Gemma 4 turn wrapper, `Source:` / `Mean Global prediction:` / `Target:` | ranked `+GENE`/`-GENE` tokens |
| `signed-json/1` | a JSON request, no preamble needed | JSON: ordered gene lists, or signed log-fold-changes |

A manifest names one in `model.dialect`, so it is inside the hash: two
manifests naming different dialects are different experiments. The format
itself lives in code, which is the point supporting the next model of this
class is a new dialect module, not a new manifest field and not a change to
scoring. `model.turn_prefix`, `turn_suffix` and `stop_token` remain as
overrides for an odd checkpoint; empty means "whatever the dialect says", and
setting one pins it in the hash.

Out of tree, without touching the package:

```python
from cell_lab import register_dialect
register_dialect(MyDialect())      # id "my-model/1"
```

Two things keep this from costing reproducibility. The id carries a version,
so a format change is a new id. And a record stores the dialect's `spec_sha256`,
so if an implementation is edited without a version bump, `reproduce` returns
`comparable: false` and names the drift rather than reporting a meaningless
delta.

Scoring never sees any of it. A dialect hands back a signed ranking from
emission order, or from real magnitudes when the model gives them and the
reversal score reads only that.

**Where the model runs.** Four backends:

| Backend | Where | Notes |
| --- | --- | --- |
| `hf_local` | this machine | Transformers. `bnb-nf4` and `bnb-int8` need an NVIDIA CUDA GPU |
| `openai_compat` | this machine | A local server: Ollama, LM Studio, vLLM, SGLang. Uses `/v1/completions` |
| `http_api` | remote | An HTTPS server you run, called at `POST /predict` |
| `fake` | nowhere | Dry runs and tests |

There is no hosted CellGemma API from any provider. Remote means a machine you
or someone you trust operates.

**Records.** `--record-dir` writes a directory named by run set id containing
the manifest, every raw run, and a self-contained `record.json` with the
scores and typed claims. Claims state prediction, never treatment.

## Setup

```bash
pip install -e '.[dev]'      # core plus pytest; the core itself has no dependencies
python -m pytest             # 150 tests
cLab doctor               # what this machine can and cannot run
```

The command is `cLab` (`clab` also works, and `cellLab` stays as a deprecated
alias). The project is CellGemma Agent Lab; only the command got shorter.

`doctor` reports the blockers all at once a missing wheel, a missing token, a
GPU too small for the chosen precision, an endpoint that is not listening —
rather than failing one at a time deep inside a model load.

### First run in one command

```bash
cLab init --perturbation metformin --smiles 'CN(C)C(N)=NC(N)=N' \
  --cell-type 'dermal fibroblast' --disease fibrosis \
  --signature-preset toy-fibrotic --with-control --smoke-test
```

That writes `manifest.json` and `control.json`, runs the whole pipeline on the
`fake` backend, and returns `needs_attention`: the list of fields still holding
a placeholder. Nothing it produces is a result the bundled presets are
**synthetic**, with real HGNC symbols in a hand-assembled order, and the
preamble is a labelled placeholder. Both facts are part of the manifest hash
and both appear in every `warnings` list, so a plumbing test cannot later be
mistaken for a measurement.

To make it real, replace four things: `--preamble-file` with the template
copied verbatim from the model repo, `--revision` with the Hugging Face
revision sha, and `--baseline-file` / `--signature-up-file` /
`--signature-down-file` with gene lists from a pinned atlas query and a real
case-control comparison. `cLab hash <file>` gives the sha256 to record.

CellGemma is a gated repository. Accept the licence on the
[model page](https://huggingface.co/google/cellgemma-e4b), then:

```bash
export HF_TOKEN=hf_...
```

### Running locally

```bash
pip install -e '.[local]'    # torch, transformers, accelerate, bitsandbytes
cLab validate manifest.json
cLab evaluate manifest.json --control control.json --record-dir records/
```

Hardware: about 8 GB of VRAM for 4-bit with 16 GB or more of system RAM, or
about 24 GB for bfloat16, plus 30 to 50 GB of disk. On Apple Silicon or CPU
only, serve a GGUF build through Ollama or LM Studio and use `--backend
openai_compat`.

### Running it on a rented GPU

`examples/serve.py` is a reference server implementing the `http_api`
contract, standard library apart from torch and transformers. Copy it to a
machine with a 24 GB GPU and run it:

```bash
HF_TOKEN=hf_... CELL_LAB_SERVER_TOKEN=$(openssl rand -hex 16) python3 serve.py
```

It binds to `127.0.0.1` by default. Reach it over an SSH tunnel rather than
opening a port: a bearer token is the only thing between a stranger and your
GPU. One request is served at a time, since a single GPU cannot run two
generations at once.

### Calling a server

```bash
export CELL_LAB_ENDPOINT_URL=https://your-gpu-service.example.com
export CELL_LAB_ENDPOINT_TOKEN=...
cLab evaluate manifest.json --backend http_api
```

The server receives `{"formatted_prompt", "max_new_tokens", "temperature",
"seed"}` and must answer `{"raw_response", "upregulated_genes",
"downregulated_genes"}`. `raw_response` is required: the score reads the order
the genes were emitted in, which two unordered lists have thrown away. Default
timeout is 180 seconds, overridden with `--timeout` or `CELL_LAB_TIMEOUT_S`.

Credentials are read from the environment only. A manifest has nowhere to put
one, because manifests are meant to be published.

### Agent frameworks

The same verbs are exposed over MCP, with no SDK dependency it is JSON-RPC
over stdio:

```bash
claude mcp add cell-lab -- cLab-mcp
```

`tools.json` is the same tool list as a static document, for a framework that
reads a file instead of speaking JSON-RPC, and a test keeps the two in sync.
`SKILL.md` carries the operating instructions, including what not to report as
a finding.

### From Python

```python
from cell_lab import Manifest, evaluate
from cell_lab.runners.factory import build_runner

manifest = Manifest.load("manifest.json")
result = evaluate(manifest, build_runner(manifest), record_dir="records/")
print(result.outcome, result.spread.median, result.warnings)
```

### Writing a manifest by hand

`cLab init` is the quick path; `examples/manifest.example.json` is the
annotated one, with every field spelled out and `REPLACE_` markers on the four
that carry scientific weight (`preamble`, `model.revision`, `cell_context`,
`disease_signature`).

Settings resolve most specific first: command line arguments, then the
manifest's `runner` block, then environment variables, then defaults.

## Keywords

**Manifest.** A JSON file pinning every input to a screen: the model and
revision, the quantization, the cell baseline, the disease signature, the
decoding settings, the stopping rule, and the hypothesis with the threshold
that would refute it. It is written before the first run, and the sha256 of its
canonical JSON is the identity of the experiment.

**Run set id.** The first 16 characters of the manifest's sha256, used to name
the record directory. Two people quoting the same id ran the same experiment;
two different ids mean two different experiments, however similar they look.

**Screen.** The unit the loop actually runs: a prompt, decoding settings, the
gene sets to score against, and a stopping rule. A manifest converts to one
automatically, but a screen can also be built ad hoc, so poking at the model
does not cost you a declared hypothesis.

**Dialect.** The only component that knows a model's input and output format,
identified as `<name>/<version>` and named in the manifest. Supporting a model
with a different prompt template or reply format is a new dialect module, not a
change to manifests, scoring or the loop.

**Preamble.** The instruction text the model was fine-tuned to receive, copied
verbatim from the model repo into the manifest. CellLab never invents one: a
scaffolded manifest leaves it empty and warns, because a guessed preamble sends
the model a format it was not trained on.

**Runner.** The thing that turns one prompt into one raw completion, and the
only component that knows what hardware answered. The loop, the scoring and the
record are identical whether the model ran locally, on a rented GPU, or on a
stub.

**Backend.** Which runner to use: `local` for Transformers on this machine,
`openai_compat` for Ollama or vLLM, `remote` for an HTTPS server holding the
model, `fake` for a stub. It is a property of your machine, not of the
experiment, so it is resolved from arguments and the environment rather than
baked into the hash.

**Cell context.** The baseline the perturbation is applied to: a ranked list of
genes expressed in the starting cell type, plus the dataset-wide mean shift.
The same drug in a different cell context is a different prediction, so the
baseline and its file hash are part of the manifest.

**Disease signature.** The genes up and down in disease relative to healthy,
split into a `U` set and a `D` set. Reversal is measured against this, so a
signature assembled differently gives a different answer and is recorded with
its file hash.

**Reversal score.** `R = -(ES(U) - ES(D)) / 2`, where each `ES` is a weighted
Kolmogorov-Smirnov enrichment statistic of that half of the signature against
the model's ranked output. It runs from -1 to 1, positive means the
perturbation pushes expression against the disease, and it is always recomputed
from the raw output rather than taken from anything the model says about
itself.

**Control.** A second manifest changing exactly one thing the model sees,
usually the cell baseline, run alongside the lead to answer "would any input
have scored this well?". A control whose prompt matches the lead's is refused,
because it would agree perfectly while testing nothing.

**Stopping rule.** How many runs to draw, in what block size, and the
thresholds at which the loop stops early. It lives in the manifest so that the
number of runs is fixed before any of them happen, rather than being raised
until the answer looks better.

**Spread.** The median, interquartile range, high, low and between-run gene
overlap across every run of a screen. The spread is the result; a single run of
a model sampled at temperature is not.

**Outcome.** The loop's reading of the spread: `separated` (cleared the control
and the runs agree), `unstable` (the runs disagree badly enough that more of
them is the wrong remedy), or `exhausted` (the budget ran out undecided).
`unstable` is a fact about the context, not a failed run.

**Record.** The directory you hand to someone else, named by the run set id,
holding the manifest, every raw completion, the parsed predictions, the
recomputed scores and the verdict. Checking someone's arithmetic from a record
needs no GPU; only generating new output does.

**Replay.** Re-running a record's manifest with `cLab reproduce` and
comparing. The seed base is in the manifest, so on the same hardware a replay
agrees exactly, which tests the harness rather than re-testing the spread; to
test an unstable result you change `seed_base`, and that changes the run set
id.

**Claim.** The typed, single-sentence statement a result emits for a provenance
graph, carrying the predicate, the two entities and the manifest hash as its
evidence pointer. Null and unstable screens emit one too, because a graph that
only ingests hits builds a biased picture of what was tried.

**Preset.** One of the bundled toy baselines and signatures, there so the first
end-to-end run takes one command. Every preset is marked `synthetic: true` and
that flag is inside the manifest hash, so a plumbing test can never later be
mistaken for a measurement.

## Status

150 tests passing. The core has no dependencies.

The prompt wrapper and the parser are no longer guesses: one real response
from `google/cellgemma-e4b` on an L4 is committed at
`tests/fixtures/cellgemma_e4b_real_output.json` and the parser is tested
against it. That run confirmed the `<|turn>` wrapper, the `+GENE`/`-GENE`
format, hyphenated symbols like `MT-CO1`, and strict alternation of sign. It
also showed the model does not stop on its own it ran to the token cap and
that an L4 in bfloat16 produces about 10.6 tokens/s, which is what makes
`max_new_tokens` the dominant cost knob.

Still unmeasured: no full screen has been run against the real model, and the
stability thresholds (`stable_iqr_max` 0.15, `stable_overlap_min` 0.40) are
placeholders that should be measured on your own hardware before they are
trusted.

## Disclaimer

CellLab produces computational predictions from a machine learning model. Its
output is not experimental evidence, not a validated finding, and not medical
advice. A high reversal score means a model predicted a transcriptional
direction in one cell context; it does not mean a compound is safe, effective,
or appropriate for any condition. Nothing here has been reviewed by any
regulatory body. Do not use it to make clinical, diagnostic, or treatment
decisions, and do not present its output as a therapeutic claim.

Predictions require wet-lab validation before they mean anything. Verify the
licence and intended-use terms of CellGemma, of any atlas or dataset you draw a
baseline or signature from, and of any compound library you screen, before
publishing or redistributing results. This software is provided as is, without
warranty of any kind.

**CellLab has no affiliation with Google.**
