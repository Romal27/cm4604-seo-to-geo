"""Program 1, step 2: our PageRank against NetworkX on the SNAP web-Google graph.

Outputs (results/p1/):
  pagerank_check.csv   per damping factor: iterations, timing, agreement with NetworkX
  pagerank_graph.json  graph statistics
  pagerank_top20_d0.85.csv  the 20 highest-ranked pages
"""
from __future__ import annotations

import gzip
import json
import sys
import time
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from geo21.pagerank import build_transition, pagerank  # noqa: E402

OUT = ROOT / "results" / "p1"
OUT.mkdir(parents=True, exist_ok=True)


def load_edges():
    with gzip.open(ROOT / "data/web-Google.txt.gz", "rt") as f:
        arr = np.loadtxt((line for line in f if not line.startswith("#")), dtype=np.int64)
    return arr[:, 0], arr[:, 1]


def main():
    src_raw, dst_raw = load_edges()
    node_ids = np.unique(np.concatenate([src_raw, dst_raw]))
    pos = {int(v): i for i, v in enumerate(node_ids)}
    src = np.searchsorted(node_ids, src_raw)
    dst = np.searchsorted(node_ids, dst_raw)
    n = len(node_ids)
    M, dangling = build_transition(src, dst, n)
    unique_edges = int(M.nnz)
    stats = {"nodes": n, "edge_lines": int(len(src_raw)), "unique_edges": unique_edges,
             "dangling_pages": int(dangling.sum()), "self_loops": int((src_raw == dst_raw).sum())}
    print(stats)
    json.dump(stats, open(OUT / "pagerank_graph.json", "w"), indent=2)

    t = time.time()
    G = nx.DiGraph()
    G.add_nodes_from(int(v) for v in node_ids)
    G.add_edges_from(zip(src_raw.tolist(), dst_raw.tolist()))
    print(f"NetworkX graph built: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges, "
          f"{time.time() - t:.1f}s")
    assert G.number_of_nodes() == n and G.number_of_edges() == unique_edges

    # Both NetworkX and our code stop when the L1 change is below n * tol. NetworkX's
    # default tol = 1e-6 gives a threshold of n * 1e-6 = 0.88 on this graph, which stops
    # after 1-2 rounds, long before convergence. We therefore record that default once
    # (as a warning) and do the real comparison at tol = 1e-12 (threshold about 9e-7).
    rows = []
    for d, tol in ((0.85, 1e-6), (0.75, 1e-12), (0.85, 1e-12), (0.95, 1e-12)):
        t = time.time()
        own, iters, deltas = pagerank(M, dangling, d=d, tol=tol, max_iter=10000)
        t_own = time.time() - t
        # A much tighter run of our own code, as a reference "true" answer.
        ref, iters_ref, _ = pagerank(M, dangling, d=d, tol=1e-15, max_iter=20000)
        t = time.time()
        nxpr = nx.pagerank(G, alpha=d, tol=tol, max_iter=10000)
        t_nx = time.time() - t
        nxv = np.array([nxpr[int(v)] for v in node_ids])

        top_nx = np.argsort(-nxv, kind="stable")[:1000]
        top_own = np.argsort(-own, kind="stable")[:1000]
        rows.append({
            "damping": d, "tol": tol, "stop_threshold_l1": n * tol, "own_iterations": iters, "own_seconds": round(t_own, 2),
            "networkx_seconds": round(t_nx, 2),
            "own_sum": float(own.sum()), "networkx_sum": float(nxv.sum()),
            "max_abs_diff_vs_networkx": float(np.max(np.abs(own - nxv))),
            "l1_diff_vs_networkx": float(np.abs(own - nxv).sum()),
            "l1_own_vs_tight_reference": float(np.abs(own - ref).sum()),
            "l1_networkx_vs_tight_reference": float(np.abs(nxv - ref).sum()),
            "tight_reference_iterations": iters_ref,
            "top100_overlap": len(set(top_nx[:100]) & set(top_own[:100])) / 100,
            "top1000_overlap": len(set(top_nx) & set(top_own)) / 1000,
            "kendall_tau_top1000": float(kendalltau(own[top_nx], nxv[top_nx]).statistic),
            "spearman_all": float(spearmanr(own, nxv).statistic),
            "top1_same": int(top_nx[0] == top_own[0]),
        })
        print(rows[-1])
        if d == 0.85 and tol == 1e-12:
            top = np.argsort(-own, kind="stable")[:20]
            indeg = np.diff(M.indptr)  # rows of M = pages linked to; row length = in-links
            pd.DataFrame({"rank": range(1, 21), "node_id": node_ids[top], "pagerank": own[top],
                          "networkx_pagerank": nxv[top], "in_links": indeg[top]}
                         ).to_csv(OUT / "pagerank_top20_d0.85.csv", index=False)
            np.save(OUT / "pagerank_own_d0.85.npy", own)
    pd.DataFrame(rows).to_csv(OUT / "pagerank_check.csv", index=False)


if __name__ == "__main__":
    main()
