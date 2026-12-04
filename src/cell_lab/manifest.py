"""The manifest: every input pinned, plus the hypothesis declared before running.

Written before the first run. The sha256 of its canonical JSON names the run
set, so changing any input changes the identity of the experiment.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "cellgemma-agent-lab/manifest/8"

#: Perturbation kinds the prompt builder knows how to describe.
KINDS = ("small_molecule", "crispr", "cytokine")

#: What a hypothesis may predict.
DIRECTIONS = ("reversal", "none", "agreement")

#: How emission position stands in for magnitude when the model gives none.
RAMPS = ("linear", "exponential")

#: Whether every predicted gene must appear in the consensus set, or any one.
GENE_MODES = ("all", "any")


class ManifestError(ValueError):
    """The manifest is incomplete or internally inconsistent.

    Carries the field that was wrong, what was expected there, and a one-line
    fix, so a caller can patch that field instead of re-reading the message.
    ``path`` is a dotted path into the manifest JSON, e.g.
    ``hypothesis.refutation`` or ``perturbation.smiles``.
    """

    def __init__(
        self,
        message: str,
        *,
        path: str = "",
        expected: str = "",
        got: Any = None,
        fix: str = "",
    ) -> None:
        super().__init__(message)
        self.path = path
        self.expected = expected
        self.got = got
        self.fix = fix

    def to_dict(self) -> dict[str, Any]:
        """The error as data. Empty fields are omitted, never guessed at."""
        out: dict[str, Any] = {"detail": str(self)}
        if self.path:
            out["path"] = self.path
        if self.expected:
            out["expected"] = self.expected
        if self.got is not None:
            out["got"] = self.got
        if self.fix:
            out["fix"] = self.fix
        return out


@dataclass(frozen=True)
class Lead:
    """Where the hypothesis came from.

    For a pequalnp lead, ``claim_ids`` and ``quotes`` carry the provenance back
    to the passages. For a hypothesis written by hand, ``source`` says so and
    the other fields may be empty.
    """

    source: str
    drug: str = ""
    disease: str = ""
    targets: tuple[str, ...] = ()
    claim_ids: tuple[str, ...] = ()
    quotes: tuple[str, ...] = ()
    rule_version: str = ""


@dataclass(frozen=True)
class Hypothesis:
    """What is being tested, and what would count as a refutation.

    ``statement`` and ``refutation`` are mandatory. A manifest without a stated
    threshold produces a record that cannot be read as anything but a search
    for a good-looking number, so the constructor refuses it.

    A declaration is only worth hashing if something checks it. Two kinds can
    be declared here:

    - **Agreement-shaped**, judged on the default path: ``min_overlap``
      predicts J will reach a value, and ``predicted_genes`` predicts signed
      genes such as ``+IL6`` will be in the consensus set. Both are read from
      the model's own output, so they are checked on every evaluation.
    - **Score-shaped**, ``expected_direction`` with ``threshold``, stated in
      terms of the reversal score. R is experimental and off by default
      (docs/scoring-sensitivity.md), so this is judged only when experimental
      scoring is requested.

    Declaring neither leaves nothing to check. ``validate`` says so, and the
    result reports ``undecided`` rather than implying a verdict.
    """

    statement: str
    refutation: str
    expected_direction: str = "reversal"
    threshold: float = 0.0
    #: Predict J will be at least this. None declares nothing about J.
    min_overlap: float | None = None
    #: Signed tokens predicted to be in the consensus set, e.g. ("+IL6", "-COL1A1").
    predicted_genes: tuple[str, ...] = ()
    #: Whether all of ``predicted_genes`` must appear, or any one of them.
    predicted_genes_mode: str = "all"

    def __post_init__(self) -> None:
        if not self.statement.strip():
            raise ManifestError(
                "hypothesis.statement must not be empty",
                path="hypothesis.statement",
                expected="a non-empty string: what you expect to happen",
                got=self.statement,
                fix="State the predicted effect in one sentence.",
            )
        if not self.refutation.strip():
            raise ManifestError(
                "hypothesis.refutation must not be empty: say what result would "
                "change your mind before running the model",
                path="hypothesis.refutation",
                expected="a non-empty string: the result that would refute you",
                got=self.refutation,
                fix=(
                    "Name the outcome that would count against the hypothesis, "
                    "e.g. 'run-to-run overlap settles below 0.5'."
                ),
            )
        if self.expected_direction not in DIRECTIONS:
            raise ManifestError(
                f"unknown expected_direction {self.expected_direction!r}",
                path="hypothesis.expected_direction",
                expected=f"one of: {', '.join(DIRECTIONS)}",
                got=self.expected_direction,
                fix="Use 'reversal' to predict the drug opposes the signature.",
            )
        if self.min_overlap is not None and not 0.0 <= self.min_overlap <= 1.0:
            raise ManifestError(
                "hypothesis.min_overlap must be in [0, 1]",
                path="hypothesis.min_overlap",
                expected="the run-to-run overlap J you predict will be reached",
                got=self.min_overlap,
                fix="Predict a value J can take, e.g. 0.5, or leave it unset.",
            )
        if self.predicted_genes_mode not in GENE_MODES:
            raise ManifestError(
                f"unknown predicted_genes_mode {self.predicted_genes_mode!r}",
                path="hypothesis.predicted_genes_mode",
                expected=f"one of: {', '.join(GENE_MODES)}",
                got=self.predicted_genes_mode,
            )
        for token in self.predicted_genes:
            if token[:1] not in {"+", "-"} or not token[1:].strip():
                raise ManifestError(
                    f"hypothesis.predicted_genes holds {token!r}, which is not "
                    "a signed gene token",
                    path="hypothesis.predicted_genes",
                    expected="tokens like '+IL6' or '-COL1A1': a sign then a symbol",
                    got=token,
                    fix=(
                        "Prefix each symbol with + for predicted up or - for "
                        "predicted down. A gene with no direction is not a "
                        "prediction the consensus set can refute."
                    ),
                )

    @property
    def is_agreement_shaped(self) -> bool:
        """Whether anything here can be judged without experimental scoring."""
        return self.min_overlap is not None or bool(self.predicted_genes)


@dataclass(frozen=True)
class Perturbation:
    """What is done to the cell.

    ``kind`` is "small_molecule", "crispr" or "cytokine". A small molecule needs
    a structure; a CRISPR or cytokine arm needs gene symbols in the model's
    vocabulary.
    """

    kind: str
    description: str
    smiles: str = ""
    inchikey: str = ""
    genes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ManifestError(
                f"unknown perturbation kind {self.kind!r}",
                path="perturbation.kind",
                expected=f"one of: {', '.join(sorted(KINDS))}",
                got=self.kind,
            )
        if self.kind == "small_molecule" and not self.smiles:
            raise ManifestError(
                "a small_molecule perturbation needs a SMILES string",
                path="perturbation.smiles",
                expected="a SMILES string identifying the compound",
                got=self.smiles,
                fix="Add the canonical SMILES; an InChIKey alone is not enough.",
            )
        if self.kind in {"crispr", "cytokine"} and not self.genes:
            raise ManifestError(
                f"a {self.kind} perturbation needs at least one gene",
                path="perturbation.genes",
                expected="a non-empty list of gene symbols",
                got=list(self.genes),
                fix=f"List the gene(s) the {self.kind} perturbation targets.",
            )


@dataclass(frozen=True)
class CellContext:
    """The baseline the model reads, and where it came from."""

    name: str
    source_genes: tuple[str, ...]
    mean_shift_genes: tuple[str, ...] = ()
    atlas: str = ""
    atlas_release: str = ""
    sha256: str = ""
    #: True for a bundled toy baseline. Hashed with everything else, and every
    #: result built on it carries a warning, so a plumbing test cannot be
    #: mistaken later for a measurement.
    synthetic: bool = False

    def __post_init__(self) -> None:
        if not self.source_genes:
            raise ManifestError(
                "cell_context.source_genes must not be empty",
                path="cell_context.source_genes",
                expected=(
                    "a ranked list of the most expressed baseline genes, "
                    "about 1000 of them"
                ),
                got=list(self.source_genes),
                fix=(
                    "Take the top expressed genes from a pinned atlas query for "
                    "this cell type, most expressed first."
                ),
            )


@dataclass(frozen=True)
class DiseaseSignature:
    """The direction the disease moves the transcriptome, as two gene sets."""

    name: str
    up: tuple[str, ...]
    down: tuple[str, ...]
    derivation: str = ""
    sha256: str = ""
    #: True for a bundled toy signature. See CellContext.synthetic.
    synthetic: bool = False

    def __post_init__(self) -> None:
        if not self.up and not self.down:
            raise ManifestError(
                "a disease signature needs at least one gene",
                path="disease_signature",
                expected="at least one gene in 'up' or 'down'",
                fix=(
                    "Add the genes a case-control comparison found moved in the "
                    "disease, split by direction."
                ),
            )
        overlap = set(self.up) & set(self.down)
        if overlap:
            raise ManifestError(
                f"{len(overlap)} gene(s) appear in both the up and down sets, "
                f"for example {sorted(overlap)[:3]}",
                path="disease_signature",
                expected="disjoint 'up' and 'down' gene sets",
                got=sorted(overlap)[:10],
                fix=(
                    "Remove the duplicated genes from one side; a gene cannot "
                    "move both ways in one comparison."
                ),
            )


@dataclass(frozen=True)
class ModelSpec:
    """Which weights, and which input/output format they expect.

    ``dialect`` is ``<name>/<version>``, resolved against ``cell_lab.dialects``.
    It is hashed because it changes what the model is sent. The remaining fields
    override an odd checkpoint; empty means "whatever the dialect says".
    """

    repo: str = "google/cellgemma-e4b"
    revision: str = ""
    dialect: str = ""
    turn_prefix: str = ""
    turn_suffix: str = ""
    stop_token: str = ""


@dataclass(frozen=True)
class DecodingSpec:
    """How the samples are drawn.

    ``max_new_tokens`` defaults well below the model card's 8192. The score
    leans on the top of the ranking rather than its tail, and 8192 tokens a run
    makes an iterative loop take an afternoon. Raise it deliberately, and record
    that you did.
    """

    temperature: float = 0.7
    do_sample: bool = True
    max_new_tokens: int = 1024
    seed_base: int = 0


@dataclass(frozen=True)
class StoppingPolicy:
    """When the service stops sampling, declared up front.

    This lives in the manifest on purpose. The calling agent owns the science:
    what to test, and what to do next. It does not get to decide mid-run that
    enough samples have been drawn, because an agent that can move the stopping
    rule while it watches the numbers can stop whenever the numbers look good.
    Declare it, hash it with everything else, and the service obeys it.

    The rule reads only J, the mean pairwise Jaccard overlap of the runs'
    signed top-``top_k`` genes. Sampling stops once J is known to within
    ``overlap_precision`` (a jackknife 95% confidence half-width), after at
    least ``min_blocks_before_stopping`` blocks. The settled J is then called
    consistent at or above ``overlap_min`` and inconsistent below it. If J is
    not yet that precise at ``max_runs`` the outcome is exhausted. Nothing
    here depends on the reversal score or its parameters.

    ``top_k`` is not a free choice. J rises with k and reaches 1.0 once k
    covers a run's whole emitted list, so ``overlap_min`` is only meaningful
    alongside the k it was set for, and both are only meaningful if runs emit
    comfortably more than k genes. ``validate`` checks that against
    ``decoding.max_new_tokens``; see docs/overlap-sensitivity.md.
    """

    block_size: int = 4
    max_runs: int = 16
    min_blocks_before_stopping: int = 2
    #: Target jackknife 95% confidence half-width for J.
    overlap_precision: float = 0.05
    overlap_min: float = 0.40
    top_k: int = 100

    def __post_init__(self) -> None:
        if self.block_size < 1:
            raise ManifestError(
                "stopping.block_size must be at least 1",
                path="stopping.block_size",
                expected="an integer of 1 or more",
                got=self.block_size,
            )
        if self.max_runs < self.block_size:
            raise ManifestError(
                "stopping.max_runs must be at least one block",
                path="stopping.max_runs",
                expected=f"an integer of at least block_size ({self.block_size})",
                got=self.max_runs,
            )
        if self.min_blocks_before_stopping < 1:
            raise ManifestError(
                "stopping.min_blocks_before_stopping must be at least 1",
                path="stopping.min_blocks_before_stopping",
                expected="an integer of 1 or more",
                got=self.min_blocks_before_stopping,
            )
        if not 0.0 < self.overlap_precision < 1.0:
            raise ManifestError(
                "stopping.overlap_precision must be in (0, 1)",
                path="stopping.overlap_precision",
                expected="how precisely J must be known before stopping, as a "
                "confidence half-width, e.g. 0.05",
                got=self.overlap_precision,
                fix="A half-width of 0 is never reached; use a small positive "
                "number such as 0.05.",
            )
        if not 0.0 <= self.overlap_min <= 1.0:
            raise ManifestError(
                "stopping.overlap_min must be in [0, 1]",
                path="stopping.overlap_min",
                expected="the settled J at or above which runs are consistent",
                got=self.overlap_min,
            )
        if self.top_k < 1:
            raise ManifestError(
                "stopping.top_k must be at least 1",
                path="stopping.top_k",
                expected="how many leading genes of each run J compares",
                got=self.top_k,
            )


@dataclass(frozen=True)
class ScoringSpec:
    """Every free parameter of the experimental reversal score, hashed with the rest.

    Read only under ``--experimental-scoring``; it never moves the stopping
    rule, the outcome or a claim. It stays in the hash so an R reported from
    two manifests is never compared across different settings.

    ``weight`` is the exponent on each gene's magnitude in the enrichment
    running sum: 0 is the unweighted Kolmogorov-Smirnov statistic, 1 the
    GSEA-style weighted one. ``ramp`` is how emission position becomes a
    magnitude when the model gave only an order: ``linear`` runs from 1 for the
    first gene emitted to 1/n for the last; ``exponential`` halves every
    ``half_life`` fraction of the list. When the dialect supplies real
    magnitudes the ramp is not used, and the result says so.

    ``half_life`` is read only by the exponential ramp, so it must be 0 for
    the linear one: a hashed number that cannot move the score would make two
    identical experiments look different.
    """

    weight: float = 1.0
    ramp: str = "linear"
    half_life: float = 0.0

    def __post_init__(self) -> None:
        if not self.weight >= 0.0:
            raise ManifestError(
                "scoring.weight must be 0 or more",
                path="scoring.weight",
                expected="a non-negative number; 1.0 is the GSEA default",
                got=self.weight,
            )
        if self.ramp not in RAMPS:
            raise ManifestError(
                f"unknown scoring.ramp {self.ramp!r}",
                path="scoring.ramp",
                expected=f"one of: {', '.join(RAMPS)}",
                got=self.ramp,
            )
        if self.ramp == "exponential" and not self.half_life > 0.0:
            raise ManifestError(
                "an exponential ramp needs a positive half_life",
                path="scoring.half_life",
                expected="a fraction of the list length, e.g. 0.25",
                got=self.half_life,
                fix="Set half_life to the fraction of the list over which "
                "magnitude halves.",
            )
        if self.ramp == "linear" and self.half_life != 0.0:
            raise ManifestError(
                "half_life has no effect on a linear ramp",
                path="scoring.half_life",
                expected="0 when ramp is 'linear'",
                got=self.half_life,
                fix="Remove half_life, or set ramp to 'exponential'.",
            )


@dataclass(frozen=True)
class RunnerSpec:
    """Where the model ran, including how it was quantized.

    A 4-bit run and a bf16 run are different experiments: quantization noise
    reorders a ranked list more readily than it changes a chat reply, and the
    score reads exactly that order. So quantization is pinned here, not treated
    as an implementation detail.
    """

    backend: str = "openai_compat"
    endpoint: str = ""
    dtype: str = "bfloat16"
    quantization: str = "none"
    device: str = ""
    library_versions: dict[str, str] = field(default_factory=dict)


def differences(a: Manifest, b: Manifest) -> list[str]:
    """Dotted paths where two manifests differ.

    Used to say what a control arm actually varied, rather than trusting that
    it varied the thing its author meant to.
    """

    def walk(x: Any, y: Any, path: str) -> list[str]:
        if isinstance(x, dict) and isinstance(y, dict):
            out: list[str] = []
            for key in sorted(set(x) | set(y)):
                out += walk(x.get(key), y.get(key), f"{path}.{key}" if path else key)
            return out
        return [] if x == y else [path]

    return walk(a.to_dict(), b.to_dict(), "")


@dataclass(frozen=True)
class Manifest:
    lead: Lead
    hypothesis: Hypothesis
    perturbation: Perturbation
    cell_context: CellContext
    disease_signature: DiseaseSignature
    model: ModelSpec = field(default_factory=ModelSpec)
    decoding: DecodingSpec = field(default_factory=DecodingSpec)
    stopping: StoppingPolicy = field(default_factory=StoppingPolicy)
    scoring: ScoringSpec = field(default_factory=ScoringSpec)
    runner: RunnerSpec = field(default_factory=RunnerSpec)
    preamble: str = ""
    notes: str = ""
    schema: str = SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def canonical_json(self) -> str:
        """Stable bytes for hashing: sorted keys, no incidental whitespace."""
        return json.dumps(
            self.to_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=False
        )

    def sha256(self) -> str:
        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()

    @property
    def run_set_id(self) -> str:
        return self.sha256()[:16]

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.write_text(
            json.dumps(self.to_dict(), indent=2, sort_keys=True, ensure_ascii=False)
            + "\n",
            encoding="utf-8",
        )
        return path

    @classmethod
    def load(cls, path: str | Path) -> Manifest:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Manifest:
        schema = data.get("schema", SCHEMA_VERSION)
        if schema != SCHEMA_VERSION:
            raise ManifestError(
                f"manifest schema {schema!r} is not {SCHEMA_VERSION!r}; "
                "a manifest from another version has to be migrated, not guessed at",
                path="schema",
                expected=SCHEMA_VERSION,
                got=schema,
                fix=f"Set 'schema' to {SCHEMA_VERSION!r} and check the fields.",
            )

        def tup(value: Any) -> tuple[Any, ...]:
            return tuple(value or ())

        lead = Lead(
            **{
                **data["lead"],
                "targets": tup(data["lead"].get("targets")),
                "claim_ids": tup(data["lead"].get("claim_ids")),
                "quotes": tup(data["lead"].get("quotes")),
            }
        )
        perturbation = Perturbation(
            **{
                **data["perturbation"],
                "genes": tup(data["perturbation"].get("genes")),
            }
        )
        context = CellContext(
            **{
                **data["cell_context"],
                "source_genes": tup(data["cell_context"].get("source_genes")),
                "mean_shift_genes": tup(data["cell_context"].get("mean_shift_genes")),
            }
        )
        signature = DiseaseSignature(
            **{
                **data["disease_signature"],
                "up": tup(data["disease_signature"].get("up")),
                "down": tup(data["disease_signature"].get("down")),
            }
        )
        hypothesis_fields = dict(data["hypothesis"])
        hypothesis_fields["predicted_genes"] = tup(
            hypothesis_fields.get("predicted_genes")
        )

        return cls(
            lead=lead,
            hypothesis=Hypothesis(**hypothesis_fields),
            perturbation=perturbation,
            cell_context=context,
            disease_signature=signature,
            model=ModelSpec(**data.get("model", {})),
            decoding=DecodingSpec(**data.get("decoding", {})),
            stopping=StoppingPolicy(**data.get("stopping", {})),
            scoring=ScoringSpec(**data.get("scoring", {})),
            runner=RunnerSpec(**data.get("runner", {})),
            preamble=data.get("preamble", ""),
            notes=data.get("notes", ""),
        )
