"""Hand-checkable tests for Program 1. Each expected value is worked out by hand
in the comment beside it, so the code is checked against the maths, not against itself."""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from geo21.pagerank import build_transition, pagerank  # noqa: E402
from geo21.text_ranking import (Index, f_sparck_jones, score_bm25,  # noqa: E402
                                score_coordination, score_sparck_jones, tokenize)


def test_sparck_jones_table_from_checkpoint2():
    # Checkpoint 2, Table 1: N = 200, f(200) = 8; n = 1, 3, 20, 90, 144 -> w = 9, 7, 4, 2, 1
    assert [f_sparck_jones(200) - f_sparck_jones(n) + 1 for n in (1, 3, 20, 90, 144)] == [9, 7, 4, 2, 1]
    # f(x) is the smallest m with 2^m >= x
    for x in range(1, 5000):
        m = f_sparck_jones(x)
        assert 2 ** m >= x and (m == 0 or 2 ** (m - 1) < x)


def test_tokenize():
    assert tokenize("The Running of the mice") == ["run", "mice"]


DOCS = [["appl", "banana"], ["appl", "appl", "cherri"], ["banana", "cherri", "date", "egg"]]


def test_coordination_and_sparck_jones():
    idx = Index(DOCS)
    # Query "appl date": doc0 has 1 term, doc1 has 1, doc2 has 1.
    assert score_coordination(idx, ["appl", "date"]).tolist() == [1, 1, 1]
    # N = 3, f(3) = 2. appl in n = 2 docs: w = 2 - 1 + 1 = 2. date in 1 doc: w = 2 - 0 + 1 = 3.
    assert score_sparck_jones(idx, ["appl", "date"]).tolist() == [2, 2, 3]


def test_bm25_by_hand():
    idx = Index(DOCS)
    # avgdl = (2 + 3 + 4) / 3 = 3. Query "appl", k1 = 1.2, b = 0.75, Lucene IDF.
    # n = 2, N = 3: idf = ln(1 + (3 - 2 + 0.5) / (2 + 0.5)) = ln(1.6)
    idf = math.log(1.6)
    # doc1: tf = 2, |D| = 3 -> norm = 1.2 * (1 - 0.75 + 0.75 * 1) = 1.2
    #       score = idf * 2 * 2.2 / (2 + 1.2) = idf * 1.375
    # doc0: tf = 1, |D| = 2 -> norm = 1.2 * (0.25 + 0.5) = 0.9
    #       score = idf * 1 * 2.2 / 1.9
    s = score_bm25(idx, ["appl"], k1=1.2, b=0.75, idf_variant="lucene")
    assert np.allclose(s, [idf * 2.2 / 1.9, idf * 1.375, 0.0])


def test_pagerank_three_pages_checkpoint_figure1():
    # Checkpoint 2, Figure 1: A -> B, A -> C, B -> C, C -> A.
    # Simplified PageRank (no damping, d = 1) has the steady state A = 0.4, B = 0.2, C = 0.4.
    src, dst = np.array([0, 0, 1, 2]), np.array([1, 2, 2, 0])
    M, dangling = build_transition(src, dst, 3)
    x, _, _ = pagerank(M, dangling, d=1.0, tol=1e-15, max_iter=10000)
    assert np.allclose(x, [0.4, 0.2, 0.4], atol=1e-9)


def test_pagerank_dangling_and_sum():
    # Page 2 has no out-links. With d = 0.85 the ranks must still add up to 1,
    # and must satisfy the PageRank equation exactly at convergence.
    src, dst = np.array([0, 1, 0]), np.array([1, 2, 2])
    M, dangling = build_transition(src, dst, 3)
    d = 0.85
    x, _, _ = pagerank(M, dangling, d=d, tol=1e-16, max_iter=10000)
    assert math.isclose(x.sum(), 1.0, abs_tol=1e-12)
    rhs = d * (M @ x + x[dangling].sum() / 3) + (1 - d) / 3
    assert np.allclose(x, rhs, atol=1e-12)


def test_link_farm_formula():
    """Step 4: a target T with m farm pages (each links to T, T links back to each),
    next to a separate 3-page loop. No page is dangling, so every page gets the same
    jump share j = (1 - d) / N, and solving by hand:
        x_T = j (1 + d m) / (1 - d^2),   x_farm = j + d x_T / m."""
    import numpy as np
    from geo21.pagerank import build_transition, pagerank
    d, m = 0.85, 3
    # pages 0,1,2 = loop; 3 = T; 4,5,6 = farm
    src = np.array([0, 1, 2, 4, 5, 6, 3, 3, 3])
    dst = np.array([1, 2, 0, 3, 3, 3, 4, 5, 6])
    N = 7
    M, dangling = build_transition(src, dst, N)
    assert not dangling.any()
    x, _, _ = pagerank(M, dangling, d=d, tol=1e-15, max_iter=10000)
    j = (1 - d) / N
    xt = j * (1 + d * m) / (1 - d * d)
    assert abs(x[3] - xt) < 1e-12
    assert abs(x[4] - (j + d * xt / m)) < 1e-12
    assert abs(x.sum() - 1) < 1e-12
    # Trust-seeded: jump only to the loop. The farm is unreachable, so it gets exactly 0.
    p = np.array([1, 1, 1, 0, 0, 0, 0], dtype=float)
    y, _, _ = pagerank(M, dangling, d=d, p=p, x0=p, tol=1e-15, max_iter=10000)
    assert np.all(y[3:] == 0)


def test_weighted_undirected_pagerank_is_degree_without_damping():
    """Step 5: on an undirected weighted graph, the walk with no damping settles at
    weighted degree / total. Graph: A-B weight 2, B-C weight 1, A-C weight 1.
    Weighted degrees A 3, B 3, C 2, so the answer is 3/8, 3/8, 2/8."""
    import numpy as np
    from geo21.pagerank import build_transition, pagerank
    a = np.array([0, 1, 0]); b = np.array([1, 2, 2]); w = np.array([2.0, 1.0, 1.0])
    M, dangling = build_transition(np.r_[a, b], np.r_[b, a], 3, weights=np.r_[w, w])
    x, _, _ = pagerank(M, dangling, d=1.0, tol=1e-15, max_iter=100000)
    assert np.allclose(x, [3 / 8, 3 / 8, 2 / 8], atol=1e-12)
    # A passes 2/3 of its rank to B and 1/3 to C
    assert abs(M[1, 0] - 2 / 3) < 1e-15 and abs(M[2, 0] - 1 / 3) < 1e-15
