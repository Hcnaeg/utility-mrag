"""Regression coverage for the offline Visual-RAG normalization path."""

from __future__ import annotations

import math

from utility_mrag.evaluation.metrics import exact_match, f1_score
from utility_mrag.evaluation.visual_rag import score_visual_rag


def test_normalization_keeps_ascii_only_punctuation_policy():
    assert exact_match("  The, BRIDGE!\t", "bridge") == 1
    assert exact_match("New_York?", "newyork") == 1
    assert exact_match("你好，朋友。", "你好朋友") == 0
    assert exact_match("ÉCOLE?", "école") == 1
    assert exact_match("École", "ecole") == 0


def test_offline_score_preserves_exact_match_and_token_f1():
    scored = score_visual_rag(
        [
            {"output": "  The, BRIDGE!\t", "answer": "bridge"},
            {"output": "red bridge bridge", "answer": "red bridge"},
            {"output": "An!", "answer": ""},
            {"output": "", "answer": "bridge"},
        ]
    )
    assert scored["num_examples"] == 4
    assert scored["exact_match"] == 0.5
    assert math.isclose(scored["f1"], 0.7)
    assert f1_score("", "bridge") == 0.0
