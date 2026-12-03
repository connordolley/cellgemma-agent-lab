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

SCHEMA_VERSION = "cellgemma-agent-lab/manifest/5"

#: Perturbation kinds the prompt builder knows how to describe.
KINDS = ("small_molecule", "crispr", "cytokine")

#: What a hypothesis may predict.
DIRECTIONS = ("reversal", "none", "agreement")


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

    Both fields are mandatory. A manifest without a stated threshold produces a
    record that cannot be read as anything but a search for a good-looking
    number, so the constructor refuses it.
    """

    statement: str
    refutation: str
    expected_direction: str = "reversal"
    threshold: float = 0.0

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
                    "e.g. 'median reversal score does not clear the control band'."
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
    decoder: str = "decoders"
    decoder_sha256: str = ""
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
    """

    block_size: int = 4
    max_runs: int = 16
    min_blocks_before_stopping: int = 2
    stable_iqr_max: float = 0.15
    stable_overlap_min: float = 0.40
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
        return cls(
            lead=lead,
            hypothesis=Hypothesis(**data["hypothesis"]),
            perturbation=perturbation,
            cell_context=context,
            disease_signature=signature,
            model=ModelSpec(**data.get("model", {})),
            decoding=DecodingSpec(**data.get("decoding", {})),
            stopping=StoppingPolicy(**data.get("stopping", {})),
            runner=RunnerSpec(**data.get("runner", {})),
            preamble=data.get("preamble", ""),
            notes=data.get("notes", ""),
        )
