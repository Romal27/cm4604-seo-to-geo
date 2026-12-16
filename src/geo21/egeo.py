"""E-GEO test set helpers (Program 1, steps 3 and 6).

format_product() copies E-GEO's own src/utils.py format_product, so BM25 sees the
same product text (title, features, description) that E-GEO's LLM judges see.
"""
from __future__ import annotations

import ast
import json
from collections import Counter
from pathlib import Path

import numpy as np

from .text_ranking import STOPWORDS, _TOKEN_RE, bm25_idf, tokenize

EGEO_DIR = Path("data/egeo/data")


def load_test(egeo_dir: Path = EGEO_DIR):
    data = json.load(open(egeo_dir / "test_data.json"))
    sel = json.load(open(egeo_dir / "test_selected_products.json"))
    return data, sel


def _join_listish(raw) -> str:
    if isinstance(raw, str) and raw:
        try:
            v = ast.literal_eval(raw)
            return " ".join(v) if isinstance(v, list) else str(raw)
        except (ValueError, SyntaxError):
            return str(raw)
    return ""


def format_product(p: dict) -> str:
    """Same text as E-GEO utils.format_product: title, features, description."""
    title = p.get("title", "")
    return f"{title}\n{_join_listish(p.get('features', ''))}\n{_join_listish(p.get('description', ''))}".strip()


def content_words(text: str) -> list[str]:
    """Lowercased words that the tokeniser keeps (not stopwords), before stemming."""
    return [w for w in _TOKEN_RE.findall(text.lower()) if w not in STOPWORDS]


def bm25_from_stats(q_tokens: list[str], cand_tokens: list[list[str]], N: int,
                    df: dict, avgdl: float, k1: float, b: float,
                    idf_variant: str = "lucene") -> np.ndarray:
    """BM25 scores for a few candidate documents, given collection statistics
    (N, document frequencies, average length) computed elsewhere.
    Same formula as text_ranking.score_bm25 (each query token occurrence counts once)."""
    s = np.zeros(len(cand_tokens))
    counts = [Counter(d) for d in cand_tokens]
    dl = np.array([len(d) for d in cand_tokens], dtype=np.float64)
    for t in q_tokens:
        n = df.get(t, 0)
        if n == 0:
            continue
        idf = bm25_idf(N, n, idf_variant)
        tf = np.array([c.get(t, 0) for c in counts], dtype=np.float64)
        norm = k1 * (1.0 - b + b * dl / avgdl)
        s += idf * tf * (k1 + 1.0) / (tf + norm)
    return s


def rank_of(scores: np.ndarray, i: int) -> int:
    """1-based rank of item i; ties go to the earlier position (same rule as top_k)."""
    better = np.sum(scores > scores[i])
    tied_before = np.sum(scores[:i] == scores[i])
    return int(better + tied_before + 1)
