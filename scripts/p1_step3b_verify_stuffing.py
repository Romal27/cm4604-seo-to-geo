"""Second, independent check of step 3 (keyword stuffing).

1. Local scope, all 2,000 queries x 2 modes x 6 repeats x 2 settings: rebuild a fresh
   text_ranking.Index on the 10 (modified) products and score with score_bm25, a
   different code path from egeo.bm25_from_stats. Compare target score and rank.
2. Local scope, 300 random queries: the bm25s library (Lucene method), scores divided
   back by (k1 + 1), which bm25s leaves out.
3. Global scope, 25 random queries x 2 modes x r in {1, 16} x 2 settings: rebuild the
   whole 17,008-product index with the one changed product and score with score_bm25.
"""
import sys
import numpy as np
import pandas as pd
import bm25s

sys.path.insert(0, "src")
sys.path.insert(0, "scripts")
from geo21.egeo import content_words, format_product, load_test, rank_of  # noqa: E402
from geo21.text_ranking import Index, score_bm25, tokenize  # noqa: E402
from p1_step3_keyword_stuffing import SETTINGS, stuffing_text  # noqa: E402

data, sel = load_test()
res = pd.read_csv("results/p1/stuffing_per_query.csv", dtype={"qid": str}).set_index(
    ["qid", "scope", "k1", "b", "mode", "r"])
qids = sorted(data, key=int)
rng = np.random.default_rng(21)

prod_tokens = {}
for q in qids:
    for p in data[q]["products"]:
        prod_tokens.setdefault(p["product_id"], tokenize(format_product(p)))


def variants(q):
    query = data[q]["query"]
    prods = data[q]["products"]
    ti = sel[q]["ind"]
    base = [prod_tokens[p["product_id"]] for p in prods]
    for mode, words in (("aware", content_words(query)), ("blind", content_words(prods[ti]["title"]))):
        for r in [0, 1, 2, 4, 8, 16]:
            add = tokenize(stuffing_text(words, r)) if r else []
            cand = list(base)
            cand[ti] = base[ti] + add
            yield mode, r, ti, cand, tokenize(query)


# 1. fresh local Index
max_diff, rank_mismatch, n = 0.0, 0, 0
for q in qids:
    for mode, r, ti, cand, qt in variants(q):
        idx = Index(cand)
        for k1, b in SETTINGS:
            s = score_bm25(idx, qt, k1=k1, b=b, idf_variant="lucene")
            row = res.loc[(q, "local", k1, b, mode, r)]
            max_diff = max(max_diff, abs(s[ti] - row["score"]))
            rank_mismatch += rank_of(s, ti) != row["rank"]
            n += 1
print(f"[1] local fresh Index: {n} cases, max |score diff| {max_diff:.2e}, rank mismatches {rank_mismatch}")

# 2. bm25s on 300 random queries
max_rel, rank_mismatch, n = 0.0, 0, 0
for q in rng.choice(qids, 300, replace=False):
    for mode, r, ti, cand, qt in variants(q):
        for k1, b in SETTINGS:
            retr = bm25s.BM25(k1=k1, b=b, method="lucene")
            retr.index(cand, show_progress=False)
            s = np.asarray(retr.get_scores(qt), dtype=np.float64) * (k1 + 1.0)
            row = res.loc[(q, "local", k1, b, mode, r)]
            max_rel = max(max_rel, abs(s[ti] - row["score"]) / max(1.0, abs(row["score"])))
            rank_mismatch += rank_of(s, ti) != row["rank"]
            n += 1
print(f"[2] bm25s local: {n} cases, max relative score diff {max_rel:.2e}, rank mismatches {rank_mismatch}")

# 3. global rebuild
pids = list(prod_tokens)
pos = {p: i for i, p in enumerate(pids)}
max_diff, rank_mismatch, n = 0.0, 0, 0
for q in rng.choice(qids, 25, replace=False):
    prods = data[q]["products"]
    for mode, r, ti, cand, qt in variants(q):
        if r not in (1, 16):
            continue
        docs = [prod_tokens[p] for p in pids]
        docs[pos[prods[ti]["product_id"]]] = cand[ti]
        idx = Index(docs)
        rows10 = [pos[p["product_id"]] for p in prods]
        for k1, b in SETTINGS:
            s = score_bm25(idx, qt, k1=k1, b=b, idf_variant="lucene")[rows10]
            row = res.loc[(q, "global", k1, b, mode, r)]
            max_diff = max(max_diff, abs(s[ti] - row["score"]))
            rank_mismatch += rank_of(s, ti) != row["rank"]
            n += 1
print(f"[3] global full rebuild: {n} cases, max |score diff| {max_diff:.2e}, rank mismatches {rank_mismatch}")
