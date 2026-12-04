# Glossary

The terms CellLab uses, in roughly the order you meet them. See the
[README](../README.md) for setup and usage.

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

**Backend.** Which runner to use: `hf_local` for Transformers on this machine,
`openai_compat` for Ollama or vLLM, `http_api` for an HTTPS server holding the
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

**Run-to-run overlap (J).** The mean pairwise Jaccard overlap of the runs'
signed top-k genes, where `+GENE` and `-GENE` count as different, so a gene
called up in one run and down in another is a disagreement. It reads only the
model's own output and has no parameter except k, which is why the stopping
rule and the outcome are built on it.

**Consensus gene set (G).** The signed genes in the top k of a strict majority
of runs, ordered by mean position. Its id, `GENESET:` plus the first 16
characters of the sha256 of the sorted set, is the object of a claim.

**Reversal score.** *Experimental, opt-in with `--experimental-scoring`.*
`R = -(ES(U) - ES(D)) / 2`, where each `ES` is a weighted
Kolmogorov-Smirnov enrichment statistic of that half of the signature against
the model's ranked output. It runs from -1 to 1, positive means the
perturbation pushes expression against the disease, and it is always recomputed
from the raw output rather than taken from anything the model says about
itself. Its free parameters, the weight exponent and the ramp that turns
emission position into magnitude, sit in the manifest's `scoring` block and are
hashed, because they move R, enough to flip its sign on real output; see
[scoring sensitivity](scoring-sensitivity.md). That is why R decides nothing:
it is reported beside a result, never used to stop, label or claim.

**Control.** A second manifest changing exactly one thing the model sees,
usually the cell baseline, run alongside the lead to answer "would a different
input have produced the same gene set?". The result reports the overlap
between the two consensus sets. A control whose prompt matches the lead's is refused,
because it would agree perfectly while testing nothing.

**Stopping rule.** How many runs to draw, in what block size, and when to
stop: once J moves by no more than `overlap_tolerance` between consecutive
blocks, after at least `min_blocks_before_stopping` blocks. It lives in the
manifest so that the rule is fixed before any run happens, rather than being
moved until the answer looks better.

**Agreement.** J, J after each block, and G, across every run of a screen.
The agreement is the result; a single run of a model sampled at temperature
is not.

**Outcome.** How the stopping rule ended: `consistent` (J settled at or above
`overlap_min`), `inconsistent` (J settled below it), or `exhausted` (J was
still moving when the budget ran out). `inconsistent` is a fact about the
model in that context, not a failed run.

**Spread.** *Experimental.* The median, interquartile range, high and low of
R across the runs, reported only under experimental scoring.

**Record.** The directory you hand to someone else, named by the run set id,
holding the manifest, every raw completion, the parsed predictions, the
recomputed agreement and the verdict. Checking someone's arithmetic from a record
needs no GPU; only generating new output does.

**Replay.** Re-running a record's manifest with `cLab reproduce` and
comparing. The seed base is in the manifest, so on the same hardware a replay
agrees exactly, which tests the harness rather than re-testing the agreement;
to test an inconsistent result you change `seed_base`, and that changes the run set
id.

**Claim.** The typed, single-sentence statement a result emits for a provenance
graph: model M, revision R, predicts gene set G for perturbation P in context
C, with run-to-run overlap J, under manifest hash H. It carries no score,
disease or confidence grade. Inconsistent and exhausted screens emit one too,
because a graph that only ingests tidy results builds a biased picture of
what was tried.

**Preset.** One of the bundled toy baselines and signatures, there so the first
end-to-end run takes one command. Every preset is marked `synthetic: true` and
that flag is inside the manifest hash, so a plumbing test can never later be
mistaken for a measurement.
