"""Independent checks for step 5.

1. NetworkX: rebuild the co-review graph as an undirected weighted nx.Graph, straight
   from the rating rows, and run nx.pagerank(weight="weight"). Compare with our values.
2. Theory: on an undirected graph, the no-damping random walk settles at
   (weighted degree) / (total weighted degree). Check that M @ pi = pi for that pi,
   which proves our weighted transition matrix is built the right way.
3. Edge count by a second method (pandas self-join instead of Python loops).
"""
import json
import sys
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from geo21.pagerank import build_transition  # noqa: E402
from p1_step5b_coreview_pagerank import D, TOL, load_ratings  # noqa: E402

pr = pd.read_csv(ROOT / "results/p1/product_pagerank.csv", dtype={"parent_asin": str})
stats = json.load(open(ROOT / "results/p1/coreview_graph.json"))
r = load_ratings().drop_duplicates(["user_id", "parent_asin"])

# 3. pairs by self-join
multi = r[r.groupby("user_id").parent_asin.transform("size") >= 2][["user_id", "parent_asin"]]
j = multi.merge(multi, on="user_id")
j = j[j.parent_asin_x < j.parent_asin_y]
pairs = j.groupby(["parent_asin_x", "parent_asin_y"]).size()
print(f"3. self-join: {len(pairs)} edges (script: {stats['edges_undirected']}), max weight {pairs.max()} "
      f"(script: {stats['edge_weight_max']}), weight-1 edges {(pairs == 1).sum()} (script: {stats['edges_weight_1']})")

# 1. NetworkX
G = nx.Graph()
G.add_nodes_from(pr.parent_asin)
G.add_weighted_edges_from((a, b, int(w)) for (a, b), w in pairs.items())
nxpr = nx.pagerank(G, alpha=D, tol=TOL, max_iter=10000, weight="weight")
v = np.array([nxpr[a] for a in pr.parent_asin])
print(f"1. NetworkX: max |difference| {np.abs(v - pr.pagerank.values).max():.2e}, "
      f"max relative difference {np.max(np.abs(v - pr.pagerank.values) / pr.pagerank.values):.2e}, "
      f"same top 100: {set(np.argsort(-v)[:100]) == set(np.argsort(-pr.pagerank.values)[:100])}")

# 2. theory
pos = {a: i for i, a in enumerate(pr.parent_asin)}
a = np.array([pos[x] for x, _ in pairs.index]); b = np.array([pos[y] for _, y in pairs.index])
w = pairs.values.astype(float)
M, dangling = build_transition(np.r_[a, b], np.r_[b, a], len(pr), weights=np.r_[w, w])
wdeg = pr.weighted_degree.values
pi = wdeg / wdeg.sum()
print(f"2. theory: |M pi - pi| max {np.abs(M @ pi - pi).max():.2e} (pi values up to {pi.max():.2e}); "
      f"weighted degree from NetworkX equals ours: {np.array_equal(np.array([G.degree(x, weight='weight') for x in pr.parent_asin]), wdeg)}")
