"""CellGemma Agent Lab: run a pinned, repeatable in-silico transcriptional screen.

Public API. Everything a caller needs is re-exported here.
"""

from .agreement import Agreement, GeneSet, consensus, jaccard, mean_pairwise_overlap
from .dialects import Dialect, available_dialects, get_dialect, register_dialect
from .doctor import diagnose
from .loop import OUTCOMES, RunSet, draw, declared_outcome, run_until_settled, verdict
from .manifest import (
    CellContext,
    DecodingSpec,
    DiseaseSignature,
    Hypothesis,
    Lead,
    Manifest,
    ManifestError,
    ModelSpec,
    Perturbation,
    RunnerSpec,
    ScoringSpec,
    StoppingPolicy,
)
from .parse import ParseError, Prediction, parse_prediction
from .prompt import PromptError, build_prompt
from .provenance import Claim, claims_from_result, result_sha256
from .record import RecordExists, write_record
from .scaffold import control_for, file_sha256, scaffold
from .schemas import ALL as SCHEMAS
from .screen import Screen, as_screen
from .service import Result, evaluate, probe, reproduce, validate
from .score import Spread, enrichment_score, reversal_score, summarize

__version__ = "0.1.0"

__all__ = [
    "Agreement",
    "GeneSet",
    "OUTCOMES",
    "consensus",
    "mean_pairwise_overlap",
    "CellContext",
    "Claim",
    "DecodingSpec",
    "Dialect",
    "DiseaseSignature",
    "Hypothesis",
    "Lead",
    "Manifest",
    "ManifestError",
    "ModelSpec",
    "ParseError",
    "Perturbation",
    "Prediction",
    "PromptError",
    "Result",
    "RunSet",
    "RunnerSpec",
    "SCHEMAS",
    "Screen",
    "Spread",
    "ScoringSpec",
    "StoppingPolicy",
    "as_screen",
    "available_dialects",
    "build_prompt",
    "claims_from_result",
    "control_for",
    "declared_outcome",
    "diagnose",
    "draw",
    "enrichment_score",
    "evaluate",
    "file_sha256",
    "get_dialect",
    "jaccard",
    "parse_prediction",
    "probe",
    "register_dialect",
    "reproduce",
    "result_sha256",
    "reversal_score",
    "run_until_settled",
    "scaffold",
    "summarize",
    "validate",
    "verdict",
    "RecordExists",
    "write_record",
]
