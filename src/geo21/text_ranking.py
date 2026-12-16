"""Classic text ranking functions, written from the formulas (Program 1, step 1).

Every ranker scores a list of tokenised documents against a tokenised query.
All rankers share one tokeniser, so any difference between them comes from the
scoring formula alone.

Formulas follow checkpoint 2:
  - coordination level matching: number of distinct query terms present
  - Sparck Jones (1972): w = f(N) - f(n) + 1, f(x) = ceil(log2 x)
  - TF-IDF (vector space, cosine-normalised "lnc.ltc" style)
  - BM25 (Robertson and Zaragoza, 2009), with two IDF variants:
      "robertson": log((N - n + 0.5) / (n + 0.5))           (checkpoint eq. 2)
      "lucene":    log(1 + (N - n + 0.5) / (n + 0.5))       (Lucene, Pyserini, bm25s)
"""
from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np
import Stemmer  # PyStemmer: Porter stemmer (the stemmer Anserini uses by default)

# A fixed English stopword list, so results do not depend on a library default.
# (The 33-word Lucene/Anserini English stopword set.)
STOPWORDS = frozenset(
    "a an and are as at be but by for if in into is it no not of on or such that the "
    "their then there these they this to was will with".split()
)

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_stemmer = Stemmer.Stemmer("porter")


def tokenize(text: str) -> list[str]:
    """Lowercase, split on non-alphanumerics, drop stopwords, stem."""
    words = [w for w in _TOKEN_RE.findall(text.lower()) if w not in STOPWORDS]
    return _stemmer.stemWords(words)


class Index:
    """A tiny inverted index: for each term, which documents contain it and how often."""

    def __init__(self, docs_tokens: list[list[str]]):
        self.N = len(docs_tokens)
        self.doc_len = np.array([len(d) for d in docs_tokens], dtype=np.float64)
        self.avgdl = float(self.doc_len.mean())
        self.postings: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        tmp: dict[str, tuple[list[int], list[int]]] = {}
        for i, toks in enumerate(docs_tokens):
            for term, tf in Counter(toks).items():
                ids, tfs = tmp.setdefault(term, ([], []))
                ids.append(i)
                tfs.append(tf)
        for term, (ids, tfs) in tmp.items():
            self.postings[term] = (np.array(ids, dtype=np.int64), np.array(tfs, dtype=np.float64))
        # Precomputed document vector norms for cosine TF-IDF.
        self._tfidf_norm = None

    def df(self, term: str) -> int:
        p = self.postings.get(term)
        return 0 if p is None else len(p[0])


def _query_terms(query_tokens: list[str], idx: Index, distinct: bool):
    terms = list(dict.fromkeys(query_tokens)) if distinct else query_tokens
    return [t for t in terms if t in idx.postings]


def score_coordination(idx: Index, q: list[str]) -> np.ndarray:
    """Score = how many distinct query terms the document contains."""
    s = np.zeros(idx.N)
    for t in _query_terms(q, idx, distinct=True):
        ids, _ = idx.postings[t]
        s[ids] += 1.0
    return s


def f_sparck_jones(x: int) -> int:
    """f(x) = m such that 2^(m-1) < x <= 2^m, i.e. ceil(log2 x); f(1) = 0."""
    if x < 1:
        raise ValueError("x must be >= 1")
    return (x - 1).bit_length()  # exact integer ceil(log2 x), no floating point


def score_sparck_jones(idx: Index, q: list[str]) -> np.ndarray:
    """Weighted coordination: sum of w = f(N) - f(n) + 1 over distinct matched query terms."""
    s = np.zeros(idx.N)
    fN = f_sparck_jones(idx.N)
    for t in _query_terms(q, idx, distinct=True):
        ids, _ = idx.postings[t]
        s[ids] += fN - f_sparck_jones(len(ids)) + 1
    return s


def _idf_plain(N: int, n: int) -> float:
    return math.log(N / n)


def score_tfidf(idx: Index, q: list[str]) -> np.ndarray:
    """Cosine TF-IDF: doc weights (1 + ln tf) * idf, query weights (1 + ln qtf) * idf,
    both vectors length-normalised. idf = ln(N / n)."""
    if idx._tfidf_norm is None:
        sq = np.zeros(idx.N)
        for term, (ids, tfs) in idx.postings.items():
            w = (1.0 + np.log(tfs)) * _idf_plain(idx.N, len(ids))
            sq[ids] += w * w
        norm = np.sqrt(sq)
        norm[norm == 0] = 1.0
        idx._tfidf_norm = norm
    qtf = Counter(t for t in q if t in idx.postings)
    s = np.zeros(idx.N)
    qnorm = 0.0
    for t, c in qtf.items():
        ids, tfs = idx.postings[t]
        idf = _idf_plain(idx.N, len(ids))
        wq = (1.0 + math.log(c)) * idf
        qnorm += wq * wq
        s[ids] += wq * (1.0 + np.log(tfs)) * idf
    if qnorm > 0:
        s = s / idx._tfidf_norm / math.sqrt(qnorm)
    return s


def bm25_idf(N: int, n: int, variant: str) -> float:
    if variant == "robertson":
        return math.log((N - n + 0.5) / (n + 0.5))
    if variant == "lucene":
        return math.log(1.0 + (N - n + 0.5) / (n + 0.5))
    raise ValueError(variant)


def score_bm25(idx: Index, q: list[str], k1: float = 0.9, b: float = 0.4,
               idf_variant: str = "lucene", distinct: bool = False) -> np.ndarray:
    """BM25. Each query term occurrence contributes once (distinct=False), as in Lucene
    and rank_bm25; set distinct=True to count each query term once."""
    s = np.zeros(idx.N)
    for t in _query_terms(q, idx, distinct=distinct):
        ids, tfs = idx.postings[t]
        idf = bm25_idf(idx.N, len(ids), idf_variant)
        norm = k1 * (1.0 - b + b * idx.doc_len[ids] / idx.avgdl)
        s[ids] += idf * tfs * (k1 + 1.0) / (tfs + norm)
    return s


def top_k(scores: np.ndarray, k: int, only_positive: bool = True) -> list[tuple[int, float]]:
    """Indices and scores of the k best documents, ties broken by document order."""
    order = np.lexsort((np.arange(len(scores)), -scores))[:k]
    out = [(int(i), float(scores[i])) for i in order]
    if only_positive:
        out = [(i, v) for i, v in out if v > 0]
    return out
