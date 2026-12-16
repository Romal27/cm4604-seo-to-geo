"""Independent checks for steps 6 and 7.

1. Kendall's tau-b re-computed with a hand-written pair-counting function (no SciPy)
   for every (query, system, judge) row and every judge pair.
2. The BM25 score of each target equals step 3's unstuffed (r = 0) global score, which
   was itself checked three ways.
3. Chance level: random orderings against each judge (tau should be about 0, and the
   judge's top product lands in the top 3 about 30% of the time).
4. Exact p-values for the significance table.
"""
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from geo21.egeo import bm25_from_stats, format_product, load_test  # noqa: E402
from geo21.text_ranking import tokenize  # noqa: E402
from p1_step6_classic_vs_judges import JUDGES, load_judges  # noqa: E402
from scipy.stats import rankdata  # noqa: E402

OUT = ROOT / "results/p1"


def tau_b(x, y):
    """Kendall tau-b by counting pairs: (C - D) / sqrt((C + D + Tx) (C + D + Ty))."""
    C = Dd = Tx = Ty = 0
    for i, j in itertools.combinations(range(len(x)), 2):
        dx, dy = np.sign(x[i] - x[j]), np.sign(y[i] - y[j])
        if dx == 0 and dy == 0:
            continue
        if dx == 0:
            Tx += 1
        elif dy == 0:
            Ty += 1
        elif dx == dy:
            C += 1
        else:
            Dd += 1
    den = math.sqrt((C + Dd + Tx) * (C + Dd + Ty))
    return (C - Dd) / den if den else float("nan")


data, sel = load_test()
judges, _ = load_judges()
pr = pd.read_csv(OUT / "product_pagerank.csv", dtype={"parent_asin": str}).set_index("parent_asin")
per = pd.read_csv(OUT / "classic_vs_judges_per_query.csv", dtype={"qid": str})

# 1. tau by hand, all rows (system rankings rebuilt here from the raw scores)
lookup = {(r.qid, r.system, r.judge): r.tau for r in per.itertuples()}
toks = {}
for q in data:
    for p in data[q]["products"]:
        toks.setdefault(p["product_id"], tokenize(format_product(p)))
N = len(toks); avgdl = sum(map(len, toks.values())) / N
df = {}
for t in toks.values():
    for term in set(t):
        df[term] = df.get(term, 0) + 1
max_d, n, target_scores = 0.0, 0, {}
for q in data:
    ids = [p["product_id"] for p in data[q]["products"]]
    bm = bm25_from_stats(tokenize(data[q]["query"]), [toks[i] for i in ids], N, df, avgdl, 0.9, 0.4)
    target_scores[q] = bm[sel[q]["ind"]]
    scores = {"bm25": bm, "pagerank": pr.loc[ids, "pagerank"].to_numpy(),
              "popularity": pr.loc[ids, "n_ratings_2023"].to_numpy(float)}
    r = {k: rankdata(-v) for k, v in scores.items()}  # average ranks for ties
    scores["bm25+pagerank"] = np.array([1 / (60 + r["bm25"][i]) + 1 / (60 + r["pagerank"][i]) for i in range(10)])
    scores["bm25+popularity"] = np.array([1 / (60 + r["bm25"][i]) + 1 / (60 + r["popularity"][i]) for i in range(10)])
    for name, sc in scores.items():
        for j in JUDGES:
            if q in judges[j]:
                # system: higher score = better; judge: lower position = better, so compare -score with position
                t = tau_b(-sc, judges[j][q])
                max_d = max(max_d, abs(t - lookup[(q, name, j)]))
                n += 1
print(f"1. tau by pair counting: {n} rows (script wrote {len(per)}), max difference {max_d:.2e}")

jj = pd.read_csv(OUT / "judge_vs_judge_per_query.csv", dtype={"qid": str})
mj = max(abs(tau_b(judges[r.judge_a][r.qid], judges[r.judge_b][r.qid]) - r.tau) for r in jj.itertuples())
print(f"   judge pairs: {len(jj)} rows, max difference {mj:.2e}")

# 2. consistency with step 3
s3 = pd.read_csv(OUT / "stuffing_per_query.csv", dtype={"qid": str})
s3 = s3[(s3.scope == "global") & (s3.k1 == 0.9) & (s3.r == 0) & (s3["mode"] == "aware")].set_index("qid").score
print(f"2. target BM25 vs step 3: max difference {max(abs(target_scores[q] - s3[q]) for q in data):.2e}")

# 3. chance level
rng = np.random.default_rng(21)
for j in JUDGES:
    taus, top3 = [], []
    for q, pos in judges[j].items():
        for _ in range(20):
            rand = rng.permutation(10) + 1.0
            taus.append(tau_b(rand, pos))
            top3.append(rand[int(np.argmin(pos))] <= 3)
    print(f"3. chance vs {j}: mean tau {np.mean(taus):+.4f}, judge's top product in random top 3: {np.mean(top3):.3f}")

# 4. exact p-values
t = pd.read_csv(OUT / "classic_vs_judges_tests.csv")
with pd.option_context("display.float_format", "{:.3g}".format, "display.width", 200):
    print(t.to_string(index=False))
