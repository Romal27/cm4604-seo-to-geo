"""PageRank by power iteration, written from the formula (Program 1, step 2).

    R(u) = (1 - d) * p(u)  +  d * [ sum over pages v linking to u of R(v) / outdeg(v)
                                    + (rank held by dangling pages) * p(u) ]

d is the damping factor (0.85 in Brin and Page, 1998). p is where the "random surfer"
jumps when bored: uniform by default, or concentrated on trusted pages for a
trust-seeded PageRank. Pages with no outgoing links ("dangling" pages) hand their
rank back through the same jump vector p, so the total rank always stays 1.
This is also how NetworkX treats dangling pages by default.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp


def build_transition(src: np.ndarray, dst: np.ndarray, n: int, weights: np.ndarray | None = None):
    """Column-stochastic link matrix M (M[u, v] = 1/outdeg(v) if v links to u),
    plus a boolean mask of dangling pages. Duplicate edges count once.

    With weights (one per edge), v passes rank to u in proportion to the weight of
    the link v -> u, M[u, v] = w(v, u) / (sum of v's outgoing weights); duplicate
    edges then add their weights. This is what NetworkX does with weight="weight"."""
    if weights is None:
        A = sp.coo_matrix((np.ones(len(src)), (src, dst)), shape=(n, n)).tocsr()
        A.data[:] = 1.0  # collapse duplicate edges
    else:
        A = sp.coo_matrix((np.asarray(weights, dtype=np.float64), (src, dst)), shape=(n, n)).tocsr()
        A.sum_duplicates()
    outdeg = np.asarray(A.sum(axis=1)).ravel()
    dangling = outdeg == 0
    inv = np.zeros(n)
    inv[~dangling] = 1.0 / outdeg[~dangling]
    # M = (D^-1 A)^T, so that x_new = M @ x pushes rank along links.
    M = (sp.diags(inv) @ A).T.tocsr()
    return M, dangling


def pagerank(M, dangling, d: float = 0.85, p: np.ndarray | None = None,
             tol: float = 1e-6, max_iter: int = 1000, x0: np.ndarray | None = None):
    """Returns (rank vector, iterations used, list of L1 changes per iteration).

    Stops when the L1 change between rounds is below n * tol, the same rule
    NetworkX uses, so the two can be compared fairly.

    x0 is the starting vector (uniform by default, as in NetworkX). For trust-seeded
    PageRank, start from p instead: then pages the seeds cannot reach hold exactly 0
    from the first round. Starting from uniform, rank placed on an unreachable loop
    shrinks by d each round but never reaches exactly 0, leaving tiny leftovers
    (around 1e-11) that would wrongly put such pages above other zero-trust pages."""
    n = M.shape[0]
    p = np.full(n, 1.0 / n) if p is None else p / p.sum()
    x = np.full(n, 1.0 / n) if x0 is None else x0 / x0.sum()
    deltas = []
    for it in range(1, max_iter + 1):
        x_new = d * (M @ x + x[dangling].sum() * p) + (1.0 - d) * p
        delta = np.abs(x_new - x).sum()
        deltas.append(delta)
        x = x_new
        if delta < n * tol:
            return x, it, deltas
    raise RuntimeError(f"PageRank did not converge in {max_iter} iterations")
