"""Program 1, step 5b: PageRank on a co-review graph of the E-GEO products.

Nodes: the 17,008 distinct products in E-GEO's 2,000 test candidate lists.
Edges: two products are linked when the same Amazon shopper rated both (Amazon Reviews
2023, all 34 categories, 0-core rating files; see p1_step5a_fetch_ratings.sh). The edge
weight is the number of such shoppers. The graph is undirected, so each edge is stored
in both directions, and rank is passed along in proportion to the weights.

Note for the viva: on an undirected graph, PageRank with no damping is exactly
proportional to each node's (weighted) degree. With damping 0.85 it stays close to it,
so we measure how close.

Outputs (results/p1/): coreview_graph.json, product_pagerank.csv, coreview_query_coverage.csv
"""
import glob
import json
import os
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from geo21.egeo import load_test  # noqa: E402
from geo21.pagerank import build_transition, pagerank  # noqa: E402

OUT = ROOT / "results" / "p1"
D, TOL = 0.85, 1e-12


def load_ratings():
    parts = []
    for f in sorted(glob.glob(str(ROOT / "data/amazon2023/egeo_ratings/*.csv"))):
        if os.path.getsize(f):
            parts.append(pd.read_csv(f, header=None, names=["user_id", "parent_asin", "rating", "timestamp"],
                                     dtype={"parent_asin": str, "user_id": str}))
    return pd.concat(parts, ignore_index=True)


def main():
    data, sel = load_test()
    os.chdir(ROOT)
    meta = {}
    for q in data:
        for p in data[q]["products"]:
            meta[p["product_id"]] = p
    asins = sorted(meta)
    pos = {a: i for i, a in enumerate(asins)}
    n = len(asins)

    r = load_ratings()
    assert r.parent_asin.isin(pos).all()
    r = r.drop_duplicates(["user_id", "parent_asin"])
    n_ratings = r.groupby("parent_asin").size()

    # pairs of products rated by the same shopper
    pair_count: dict[tuple[int, int], int] = {}
    for _, items in r.groupby("user_id").parent_asin:
        if len(items) < 2:
            continue
        idx = sorted(pos[a] for a in items)
        for a, b in combinations(idx, 2):
            pair_count[(a, b)] = pair_count.get((a, b), 0) + 1
    a = np.array([k[0] for k in pair_count]); b = np.array([k[1] for k in pair_count])
    w = np.array(list(pair_count.values()), dtype=np.float64)
    src = np.concatenate([a, b]); dst = np.concatenate([b, a]); ww = np.concatenate([w, w])

    M, dangling = build_transition(src, dst, n, weights=ww)
    x, it, _ = pagerank(M, dangling, d=D, tol=TOL, max_iter=10000)
    Mu, dang_u = build_transition(src, dst, n)
    xu, it_u, _ = pagerank(Mu, dang_u, d=D, tol=TOL, max_iter=10000)

    A = sp.coo_matrix((ww, (src, dst)), shape=(n, n)).tocsr()
    deg = np.diff(A.indptr)
    wdeg = np.asarray(A.sum(axis=1)).ravel()
    ncomp, lab = connected_components(A, directed=False)
    comp_sizes = np.bincount(lab)
    connected = deg > 0

    df = pd.DataFrame({"parent_asin": asins, "pagerank": x, "pagerank_unweighted": xu, "degree": deg,
                       "weighted_degree": wdeg,
                       "n_ratings_2023": [int(n_ratings.get(s, 0)) for s in asins],
                       "rating_number_meta": [meta[s]["rating_number"] for s in asins],
                       "component_size": comp_sizes[lab]})
    df.to_csv(OUT / "product_pagerank.csv", index=False)

    c = df[connected]
    stats = {
        "products": n, "products_with_ratings": int((df.n_ratings_2023 > 0).sum()),
        "ratings_kept": int(len(r)), "shoppers": int(r.user_id.nunique()),
        "shoppers_with_2plus": int((r.groupby("user_id").size() >= 2).sum()),
        "edges_undirected": int(len(w)), "edge_weight_max": int(w.max()), "edges_weight_1": int((w == 1).sum()),
        "products_with_links": int(connected.sum()), "isolated_products": int((~connected).sum()),
        "components_including_isolated": int(ncomp), "largest_component": int(comp_sizes.max()),
        "rounds_weighted": it, "rounds_unweighted": it_u, "pagerank_sum": float(x.sum()),
        "spearman_pr_vs_weighted_degree_linked": float(spearmanr(c.pagerank, c.weighted_degree).statistic),
        "spearman_pr_vs_n_ratings_linked": float(spearmanr(c.pagerank, c.n_ratings_2023).statistic),
        "spearman_pr_vs_rating_number_linked": float(spearmanr(c.pagerank, c.rating_number_meta).statistic),
        "spearman_weighted_vs_unweighted_linked": float(spearmanr(c.pagerank, c.pagerank_unweighted).statistic),
        "spearman_n_ratings_vs_rating_number_all": float(spearmanr(df.n_ratings_2023, df.rating_number_meta).statistic),
    }
    json.dump(stats, open(OUT / "coreview_graph.json", "w"), indent=2)
    print(json.dumps(stats, indent=2))

    # How useful is this for the 2,000 queries? Count linked products per candidate list.
    linked = dict(zip(df.parent_asin, connected))
    cov = pd.DataFrame([{"qid": q, "linked_in_10": sum(linked[p["product_id"]] for p in data[q]["products"]),
                         "target_linked": bool(linked[data[q]["products"][sel[q]["ind"]]["product_id"]])}
                        for q in data])
    cov.to_csv(OUT / "coreview_query_coverage.csv", index=False)
    print(cov.linked_in_10.describe())
    print("queries where all 10 linked:", (cov.linked_in_10 == 10).sum(), " none linked:", (cov.linked_in_10 == 0).sum(),
          " target linked:", cov.target_linked.sum())


if __name__ == "__main__":
    main()
