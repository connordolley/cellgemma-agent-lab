# CellGemma Agent Lab

CellLab runs [CellGemma](https://huggingface.co/google/cellgemma-e4b)
perturbation predictions repeatedly from a single pinned description of an
experiment, scores how strongly the predicted transcriptional change opposes a
disease signature, checks whether the runs agree, and writes a record anyone
else can re-run.

It is a library and a command line tool. It does no reasoning: you, or an
agent harness such as Claude Code, decide what to test and write it down as a
manifest. CellLab executes that manifest and reports what came back.

- Command: `cLab` (`clab` also works; `cellLab` is a deprecated alias)
- Import package: `cell_lab`
- Distribution: `cellgemma-agent-lab`

Terms are defined in the [glossary](docs/glossary.md).

## Why

A single CellGemma run is not a result. Generation is sampled, so the same
prompt gives a different ranked gene list each time, and the ranking is what
the score reads. CellLab draws repeatedly until the median score settles or the
runs are shown to disagree, and reports which happened.

Everything that changes the answer goes in a **manifest**: perturbation, cell
context, disease signature, model revision, quantization, decoding parameters,
run count, and the thresholds the result will be judged against. The manifest
is hashed, and the first 16 characters of the hash are the run set id. That
lets you:

- **Re-run someone's exact experiment** with `cLab reproduce <record>`, control
  arm included. The replay is written beside the original, never over it.
- **Tell when two results are not comparable.** Change the quantization or the
  token cap and the hash changes.
- **Check the arithmetic without a GPU.** Records store every raw output, and
  scores are recomputed from them.
- **Catch a moved goalpost.** Stopping rule and thresholds are hashed with the
  manifest, so they are fixed before the first run.
- **Trust the nulls.** Every evaluated manifest produces a record, including
  the ones that found nothing.
- **Spot a control that controls nothing.** A control whose prompt matches the
  lead's would agree perfectly while testing nothing, so `evaluate` refuses it.

The format is JSON with a published schema (`cLab schema result|claim|progress`).

## Commands

Each verb writes exactly one JSON object to stdout; progress goes to stderr.

| Verb | Purpose |
| --- | --- |
| `doctor` | Check this machine: GPU and VRAM, packages, `HF_TOKEN`, endpoint reachability |
| `presets` | List the bundled synthetic baselines and signatures |
| `dialects` | List the model input/output formats available |
| `init` | Scaffold a valid manifest, and optionally smoke-test it |
| `hash` | sha256 of a file, for a manifest's `sha256` field |
| `validate` | Check a manifest and print its hash before spending GPU time |
| `evaluate` | Run it, score it, record it |
| `probe` | Send a raw prompt and show what came back |
| `prompt` | Print the prompt a manifest renders, and its hash |
| `reproduce` | Re-run an existing record and compare against it |
| `schema` | JSON Schema for `result`, `claim` or `progress` |

Exit codes: `0` succeeded, `2` manifest rejected, `3` backend failed. A weak or
null result still exits `0`. An exit-2 error names the field, what was
expected and how to fix it, so a caller can patch one field and retry:

```json
{"ok": false, "error": "manifest",
 "path": "hypothesis.refutation",
 "expected": "a non-empty string: the result that would refute you",
 "got": "", "fix": "Name the outcome that would count against the hypothesis, ..."}
```

**Result.** `outcome` is `separated` (cleared the control), `null` (did not),
`unstable` (runs disagreed), `exhausted` (run cap reached undecided) or
`unscored`. Alongside it: the median reversal score in [-1, 1] (positive means
reversal), the spread, top-gene overlap between runs, the thresholds used,
per-run detail, and a comparison with the declared hypothesis. **Read
`warnings` before the score**: it carries unparsed runs, disagreement, outputs
that hit the token cap, and anything else that argues against the headline.

**Records.** `--record-dir` writes a directory named by run set id with the
manifest, every raw run, and a self-contained `record.json` with scores and
typed claims. Claims state prediction, never treatment.

## Dialects and backends

A *dialect* owns one model's prompt template and output parsing; nothing else
in the package knows the format. A manifest names one in `model.dialect`, so it
is part of the hash.

| Dialect | Input | Output |
| --- | --- | --- |
| `cellgemma-e4b/1` | Gemma 4 turn wrapper, `Source:` / `Mean Global prediction:` / `Target:` | ranked `+GENE`/`-GENE` tokens |
| `signed-json/1` | a JSON request | ordered gene lists, or signed log-fold-changes |

Add one out of tree with `cell_lab.register_dialect(MyDialect())`. Records store
the dialect's `spec_sha256`, so an implementation edited without a version bump
makes `reproduce` report `comparable: false`.

| Backend | Where | Notes |
| --- | --- | --- |
| `hf_local` | this machine | Transformers. `bnb-nf4` / `bnb-int8` need an NVIDIA CUDA GPU |
| `openai_compat` | this machine | Ollama, LM Studio, vLLM, SGLang via `/v1/completions` |
| `http_api` | remote | An HTTPS server you run, at `POST /predict` |
| `fake` | nowhere | Dry runs and tests |

There is no hosted CellGemma API. Remote means a machine you or someone you
trust operates.

## Setup

```bash
pip install -e '.[dev]'      # core plus pytest; the core has no dependencies
python -m pytest
cLab doctor                  # reports every blocker on this machine at once
```

### First run

```bash
cLab init --perturbation metformin --smiles 'CN(C)C(N)=NC(N)=N' \
  --cell-type 'dermal fibroblast' --disease fibrosis \
  --signature-preset toy-fibrotic --with-control --smoke-test
```

This writes `manifest.json` and `control.json`, runs the pipeline on the
`fake` backend, and lists the fields still holding a placeholder under
`needs_attention`. The bundled presets are **synthetic** and the preamble is a
placeholder; both are flagged in the hash and in every `warnings` list.

To make it real, supply `--preamble-file` (the template copied verbatim from
the model repo), `--revision` (the Hugging Face revision sha), and
`--baseline-file` / `--signature-up-file` / `--signature-down-file` from a
pinned atlas query and a real case-control comparison. `cLab hash <file>`
gives the sha256 to record. `examples/manifest.example.json` spells out every
field by hand.

CellGemma is gated: accept the licence on the
[model page](https://huggingface.co/google/cellgemma-e4b), then set `HF_TOKEN`.

### Running the model

Locally:

```bash
pip install -e '.[local]'    # torch, transformers, accelerate, bitsandbytes
cLab validate manifest.json
cLab evaluate manifest.json --control control.json --record-dir records/
```

Needs about 8 GB VRAM for 4-bit (with 16 GB+ RAM) or 24 GB for bfloat16, plus
30–50 GB disk. On Apple Silicon or CPU, serve a GGUF build through Ollama or LM
Studio and use `--backend openai_compat`.

On a rented GPU, `examples/serve.py` is a reference `http_api` server:

```bash
HF_TOKEN=hf_... CELL_LAB_SERVER_TOKEN=$(openssl rand -hex 16) python3 serve.py
```

It binds to `127.0.0.1`; reach it over an SSH tunnel rather than opening a
port. Then call it:

```bash
export CELL_LAB_ENDPOINT_URL=https://your-gpu-service.example.com
export CELL_LAB_ENDPOINT_TOKEN=...
cLab evaluate manifest.json --backend http_api
```

The server receives `{"formatted_prompt", "max_new_tokens", "temperature",
"seed"}` and returns `{"raw_response", "upregulated_genes",
"downregulated_genes"}`; `raw_response` is required because the score reads
emission order. Timeout defaults to 180 s (`--timeout` or `CELL_LAB_TIMEOUT_S`).

Credentials come from the environment only; manifests have nowhere to hold one,
because they are meant to be published. Settings resolve command line, then the
manifest's `runner` block, then environment, then defaults.

### Agents and Python

The verbs are exposed over MCP (JSON-RPC over stdio, no SDK):

```bash
claude mcp add cell-lab -- cLab-mcp
```

`tools.json` is the same tool list as a static file, and `SKILL.md` carries the
operating instructions, including what not to report as a finding.

```python
from cell_lab import Manifest, evaluate
from cell_lab.runners.factory import build_runner

manifest = Manifest.load("manifest.json")
result = evaluate(manifest, build_runner(manifest), record_dir="records/")
print(result.outcome, result.spread.median, result.warnings)
```

## Status

150 tests passing. The prompt wrapper and parser are tested against one real
`google/cellgemma-e4b` response from an L4, committed at
`tests/fixtures/cellgemma_e4b_real_output.json`. It confirmed the `<|turn>`
wrapper, the `+GENE`/`-GENE` format, hyphenated symbols like `MT-CO1`, and
strict sign alternation. It also showed the model runs to the token cap rather
than stopping, at about 10.6 tokens/s in bfloat16, so `max_new_tokens` is the
dominant cost knob.

Not yet measured: no full screen has been run against the real model, and the
stability thresholds (`stable_iqr_max` 0.15, `stable_overlap_min` 0.40) are
placeholders to measure on your own hardware before trusting.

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
