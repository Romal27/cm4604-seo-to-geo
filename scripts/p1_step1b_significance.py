"""Program 1, step 1b: are the differences between ladder rungs real?
Paired tests on per-query nDCG@10 (300 SciFact queries), using the saved runs."""
from pathlib import Path
import numpy as np, pandas as pd, pytrec_eval
from scipy.stats import ttest_rel, wilcoxon

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "p1"
qr = pd.read_csv(ROOT / "data/scifact-qrels/test.tsv", sep="\t", dtype=str)
qrels = {}
for a, b, c in qr.itertuples(index=False):
    qrels.setdefault(a, {})[b] = int(c)

def load(name):
    run = {}
    for line in open(OUT / "runs" / f"{name}.trec"):
        q, _, d, _, s, _ = line.split()
        run.setdefault(q, {})[d] = float(s)
    per = pytrec_eval.RelevanceEvaluator(qrels, {"ndcg_cut_10"}).evaluate(run)
    return np.array([per.get(q, {}).get("ndcg_cut_10", 0.0) for q in sorted(qrels)])

pairs = [("a_coordination", "b_sparck_jones_1972"), ("b_sparck_jones_1972", "c_tfidf_cosine"),
         ("c_tfidf_cosine", "d_own_bm25_robertson_k1.2_b0.75"), ("c_tfidf_cosine", "d_own_bm25_lucene_k0.9_b0.4"),
         ("d_own_bm25_lucene_k0.9_b0.4", "f_anserini_lucene_k0.9_b0.4")]
rows = []
for a, b in pairs:
    x, y = load(a), load(b)
    rows.append({"from": a, "to": b, "mean_from": x.mean(), "mean_to": y.mean(), "diff": y.mean() - x.mean(),
                 "queries_better": int((y > x).sum()), "queries_worse": int((y < x).sum()),
                 "paired_t_p": ttest_rel(y, x).pvalue, "wilcoxon_p": wilcoxon(y, x).pvalue})
df = pd.DataFrame(rows)
df.to_csv(OUT / "ladder_significance.csv", index=False)
pd.set_option("display.width", 250)
print(df.round(4).to_string(index=False))
