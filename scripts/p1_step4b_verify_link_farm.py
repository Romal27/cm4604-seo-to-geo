"""Independent checks for step 4.

1. Textbook formula. Add a brand-new target page with m farm pages and no other links.
   With uniform jump, every page also receives an equal share of the dangling rank, so
   each page gets a base amount j = ((1 - d) + d * Dm) / N, where Dm is the rank held by
   dangling pages. Then, solving the two-page system by hand:
     one_way (target links nowhere):  x_farm = j,  x_target = j * (1 + d m)
     optimal (target links back):     x_target = j (1 + d m) / (1 - d^2),  x_farm = j + d x_target / m
   Under trust-seeded PageRank the farm is unreachable from the seeds, so all of it gets 0.
2. NetworkX. For 2 targets from step 4 (optimal farm, m = 100), recompute standard and
   trust-seeded PageRank with nx.pagerank (personalization = the seeds) and compare.
"""
import sys
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from geo21.pagerank import build_transition, pagerank  # noqa: E402
from p1_step4_link_farm import D, TOL, N_SEEDS, add_farm, load_graph, position  # noqa: E402

src, dst, node_ids = load_graph()
n0 = len(node_ids)
base = np.load(ROOT / "results/p1/linkfarm_base_pr.npy")
seeds = np.zeros(n0, dtype=bool)
seeds[np.argsort(-base, kind="stable")[:N_SEEDS]] = True

print("1. textbook formula, brand-new target")
for shape in ("one_way", "optimal"):
    for m in (10, 1000):
        # new target = index n0, farm = n0+1 .. n0+m
        s2, d2, n2 = add_farm(src, dst, n0 + 1, n0, m, shape)
        M, dang = build_transition(s2, d2, n2)
        x, it, _ = pagerank(M, dang, d=D, tol=TOL, max_iter=10000)
        j = ((1 - D) + D * x[dang].sum()) / n2
        if shape == "one_way":
            xt, xf = j * (1 + D * m), j
        else:
            xt = j * (1 + D * m) / (1 - D * D)
            xf = j + D * xt / m
        p = np.zeros(n2); p[:n0][seeds] = 1
        y, _, _ = pagerank(M, dang, d=D, p=p, tol=TOL, max_iter=10000, x0=p)
        print(f"  {shape:8s} m={m:5d}: target {x[n0]:.6e} vs formula {xt:.6e} (rel diff {abs(x[n0]-xt)/xt:.1e}); "
              f"farm page {x[n0+1]:.6e} vs {xf:.6e} (rel diff {abs(x[n0+1]-xf)/xf:.1e}); "
              f"x_t / j = {x[n0]/j:.4f}; trust of target and farm: {y[n0:].max():.1e}")

print("2. NetworkX, real targets, optimal farm of 100")
res = pd.read_csv(ROOT / "results/p1/linkfarm_per_target.csv")
for tg in res.target_index.unique()[:2]:
    s2, d2, n2 = add_farm(src, dst, n0, int(tg), 100, "optimal")
    G = nx.DiGraph()
    G.add_nodes_from(range(n2))
    G.add_edges_from(zip(s2.tolist(), d2.tolist()))
    pr = nx.pagerank(G, alpha=D, tol=TOL, max_iter=10000)
    tr = nx.pagerank(G, alpha=D, tol=TOL, max_iter=10000,
                     personalization={int(i): 1.0 for i in np.flatnonzero(seeds)},
                     nstart={int(i): 1.0 for i in np.flatnonzero(seeds)})
    xv = np.array([pr[i] for i in range(n2)])
    yv = np.array([tr[i] for i in range(n2)])
    row = res[(res.target_index == tg) & (res["shape"] == "optimal") & (res.farm_size == 100)].iloc[0]
    print(f"  target {row.target}: PR own {row.pr_after:.6e} nx {xv[tg]:.6e}; position own {row.pos_after} nx {position(xv, tg, n0)}; "
          f"trust own {row.trust_after:.6e} nx {yv[tg]:.6e}; trust position own {row.trust_pos_after} nx {position(yv, tg, n0)}")
