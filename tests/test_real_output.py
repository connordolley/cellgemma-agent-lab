"""The parser, checked against one captured response from google/cellgemma-e4b on
an L4. Provenance: tests/fixtures/cellgemma_e4b_real_output.json.
"""

from __future__ import annotations

import json
from pathlib import Path

from cell_lab.dialects import CellGemmaDialect
from cell_lab.parse import parse_prediction

FIXTURE = json.loads(
    (Path(__file__).parent / "fixtures" / "cellgemma_e4b_real_output.json").read_text()
)
RAW = FIXTURE["raw_response"]


def test_the_parser_reads_real_model_output():
    parsed = parse_prediction(RAW)
    assert len(parsed) == 128
    assert parsed.dropped == 0
    assert parsed.genes[0] == "PTPN2"
    assert parsed.signs[0] == 1
    assert parsed.genes[-1] == "ECE1"
    assert parsed.signs[-1] == -1


def test_hyphenated_gene_symbols_survive():
    parsed = parse_prediction(RAW)
    assert "MT-CO1" in parsed.up
    assert "MT-ND6" in parsed.up
    assert not any(g in ("MT", "CO1", "ND6") for g in parsed.genes)


def test_the_model_alternates_sign_strictly():
    parsed = parse_prediction(RAW)
    assert parsed.signs == tuple(
        1 if i % 2 == 0 else -1 for i in range(len(parsed.signs))
    )
    assert len(parsed.up) == len(parsed.down) == 64


def test_the_ranking_puts_the_strongest_moves_at_each_end():
    ranking = parse_prediction(RAW).signed_ranking()
    assert ranking[0][0] == "PTPN2"
    assert ranking[-1][0] == "RND3"
    assert ranking[0][1] > 0 > ranking[-1][1]
    weights = [w for _, w in ranking]
    assert weights == sorted(weights, reverse=True)


def test_the_dialect_and_the_bare_parser_agree_on_real_output():
    assert CellGemmaDialect().parse(RAW).genes == parse_prediction(RAW).genes


def test_the_servers_own_gene_lists_match_the_raw_text():
    parsed = parse_prediction(RAW)
    assert set(parsed.up) >= {"PTPN2", "TIMP2", "P4HB"}
    assert set(parsed.down) >= {"IL1B", "CXCL8", "MMP1"}
    assert not set(parsed.up) & set(parsed.down)


def test_generation_hit_the_token_cap():
    assert FIXTURE["tokens"] == FIXTURE["request"]["max_new_tokens"]
