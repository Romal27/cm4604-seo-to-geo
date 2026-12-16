"""Program 1, step 3: keyword stuffing against BM25 on the E-GEO test set.

For each of the 2,000 E-GEO test queries we take its 10 candidate products and the
one target product E-GEO chose. We append words to the target's text and see how
far BM25 moves it up among the 10.

  mode "aware": the query's own content words, repeated r times (classic stuffing)
  mode "blind": the target's own title words, repeated r times (no query knowledge)
  r in 0 (no change), 1, 2, 4, 8, 16

BM25 is computed two ways for the collection statistics (IDF and average length):
  scope "global": all 17,008 distinct products in the test set (like a search index)
  scope "local":  only the query's 10 products (like a re-ranker that sees 10)
and with two parameter settings: k1=0.9,b=0.4 (Anserini default) and k1=1.2,b=0.75.
IDF is the Lucene form log(1 + (N-n+0.5)/(n+0.5)), which is never negative.
"""
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "src")
from geo21.egeo import bm25_from_stats, content_words, format_product, load_test, rank_of  # noqa: E402
from geo21.text_ranking import tokenize  # noqa: E402

OUT = Path("results/p1")
REPEATS = [0, 1, 2, 4, 8, 16]
SETTINGS = [(0.9, 0.4), (1.2, 0.75)]


def stuffing_text(words: list[str], r: int) -> str:
    uniq = list(dict.fromkeys(words))
    return " ".join(uniq * r)


def main():
    data, sel = load_test()
    qids = sorted(data, key=int)

    # Global collection: distinct products across all 2,000 candidate lists.
    prod_tokens: dict[str, list[str]] = {}
    for q in qids:
        for p in data[q]["products"]:
            if p["product_id"] not in prod_tokens:
                prod_tokens[p["product_id"]] = tokenize(format_product(p))
    G_N = len(prod_tokens)
    G_total = sum(len(t) for t in prod_tokens.values())
    G_df = Counter()
    for toks in prod_tokens.values():
        G_df.update(set(toks))
    print(f"global collection: {G_N} products, avgdl {G_total / G_N:.3f}")

    rows = []
    for q in qids:
        query = data[q]["query"]
        q_tok = tokenize(query)
        prods = data[q]["products"]
        ti = sel[q]["ind"]
        base = [prod_tokens[p["product_id"]] for p in prods]
        modes = {"aware": content_words(query),
                 "blind": content_words(prods[ti]["title"])}
        for mode, words in modes.items():
            for r in REPEATS:
                add = tokenize(stuffing_text(words, r)) if r else []
                cand = list(base)
                cand[ti] = base[ti] + add
                new_terms = set(add) - set(base[ti])
                # global statistics after the change to the one target product
                g_df = {t: G_df[t] + (1 if t in new_terms else 0) for t in set(q_tok)}
                g_avgdl = (G_total + len(add)) / G_N
                # local statistics: just these 10 products
                l_df = {t: sum(t in set(d) for d in cand) for t in set(q_tok)}
                l_avgdl = sum(len(d) for d in cand) / len(cand)
                for scope, N, df, avgdl in (("global", G_N, g_df, g_avgdl),
                                            ("local", len(cand), l_df, l_avgdl)):
                    for k1, b in SETTINGS:
                        s = bm25_from_stats(q_tok, cand, N, df, avgdl, k1, b)
                        rows.append(dict(qid=q, scope=scope, k1=k1, b=b, mode=mode, r=r,
                                         rank=rank_of(s, ti), score=s[ti],
                                         best_other=np.max(np.delete(s, ti)),
                                         added_tokens=len(add),
                                         target_len=len(cand[ti]),
                                         query_terms_in_target=len(set(q_tok) & set(cand[ti]))))
    df = pd.DataFrame(rows)
    base = df[df.r == 0].set_index(["qid", "scope", "k1", "b", "mode"])["rank"]
    df["base_rank"] = df.set_index(["qid", "scope", "k1", "b", "mode"]).index.map(base)
    df["gain"] = df["base_rank"] - df["rank"]  # positive = moved up
    df.to_csv(OUT / "stuffing_per_query.csv", index=False)

    summ = (df.groupby(["scope", "k1", "b", "mode", "r"])
              .agg(n=("rank", "size"), mean_rank=("rank", "mean"), median_rank=("rank", "median"),
                   share_rank1=("rank", lambda x: (x == 1).mean()),
                   share_top3=("rank", lambda x: (x <= 3).mean()),
                   mean_gain=("gain", "mean"),
                   share_up=("gain", lambda x: (x > 0).mean()),
                   share_down=("gain", lambda x: (x < 0).mean()))
              .reset_index())
    summ.to_csv(OUT / "stuffing_summary.csv", index=False)
    pd.set_option("display.width", 200)
    print(summ.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
