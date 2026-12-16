"""Independent checks for Program 2 part A.

1. E-GEO's own numbers: every style x judge mean we recompute equals statistics.txt.
2. Misalignment, a second signal: for each row, the share of the target title's first
   four processed words that appear in the rewrite, for the row's own target and for
   the next row's target. Compared between rows we call misaligned and the rest.
3. BM25 after rewriting, a second way: for 40 random (style, query) pairs, rebuild the
   whole 17,008-product index with the rewrite in place and score with score_bm25.
4. Significance: Wilcoxon signed-rank test of the clean-row gains against 0.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from geo21.egeo import format_product, load_test, rank_of  # noqa: E402
from geo21.text_ranking import Index, score_bm25, tokenize  # noqa: E402

RES = ROOT / "data/egeo/results/INITIAL_PROMPT_RESULTS"
OUT = ROOT / "results/p2"
data, sel = load_test()
s = pd.read_csv(OUT / "released_summary.csv")
print(f"1. cells {len(s)}; |recomputed - statistics.txt| max {np.abs(s.recomputed_mean - s.stat_mean).max():.4f} "
      f"(statistics.txt has 3-4 decimals); rows where E-GEO's improvement disagrees with the rankings: {s.n_disagree.sum()}")

al = pd.read_csv(OUT / "released_alignment.csv").set_index("qid")
rows = []
for style in ["simple", "unique", "competitive"]:
    d = pd.read_csv(RES / style / "GPT-4.1" / "test_results.csv")
    for k in range(len(d) - 1):
        rw = set(tokenize(str(d.optimized_product[k])))
        def head(i):
            r = d.iloc[i]
            return tokenize(data[str(r.query_id)]["products"][r.rand_idx]["title"])[:4]
        h0, h1 = head(k), head(k + 1)
        rows.append(dict(style=style, mis=al.misaligned[d.query_id[k]],
                         own=np.mean([w in rw for w in h0]), nxt=np.mean([w in rw for w in h1])))
x = pd.DataFrame(rows)
print("2. share of title's first 4 words found in the rewrite (mean):")
print(x.groupby(["style", "mis"])[["own", "nxt"]].mean().round(3).to_string())

toks = {}
for q in data:
    for p in data[q]["products"]:
        toks.setdefault(p["product_id"], tokenize(format_product(p)))
pids = list(toks); pos = {p: i for i, p in enumerate(pids)}
per = pd.read_csv(OUT / "released_per_query.csv")
rng = np.random.default_rng(21)
sample = per[(per.judge == "GPT-4.1") & per.aligned].sample(40, random_state=21)
mism = 0
for r in sample.itertuples():
    d = pd.read_csv(RES / r.style / "GPT-4.1" / "test_results.csv").set_index("query_id")
    q = str(r.qid); ti = sel[q]["ind"]; prods = data[q]["products"]
    docs = [toks[p] for p in pids]
    docs[pos[prods[ti]["product_id"]]] = tokenize(str(d.loc[r.qid, "optimized_product"]))
    sc = score_bm25(Index(docs), tokenize(data[q]["query"]), k1=0.9, b=0.4)[[pos[p["product_id"]] for p in prods]]
    mism += rank_of(sc, ti) != r.bm25_after
print(f"3. full-rebuild BM25 rank after rewrite: {len(sample)} cases, mismatches {mism}")

clean = per[per.aligned]
t = clean.groupby(["style", "judge"]).judge_gain.agg(["mean", "size", lambda v: wilcoxon(v).pvalue]).reset_index()
t.columns = ["style", "judge", "mean", "n", "wilcoxon_p"]
t.to_csv(OUT / "released_clean_tests.csv", index=False)
print("4. clean-row cells significantly above 0 (p<0.05):", int(((t["mean"] > 0) & (t.wilcoxon_p < 0.05)).sum()),
      " below 0:", int(((t["mean"] < 0) & (t.wilcoxon_p < 0.05)).sum()), " of", len(t))
