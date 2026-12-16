"""Program 1, steps 6 and 7: the classic engine against E-GEO's AI judges.

Step 6. For each of the 2,000 E-GEO test queries, score its 10 candidate products with
  bm25        BM25 (k1 0.9, b 0.4, Lucene IDF, statistics from all 17,008 products, as step 3)
  pagerank    co-review PageRank from step 5
  popularity  number of Amazon 2023 ratings (step 5)
  bm25+pagerank, bm25+popularity: reciprocal rank fusion (Cormack et al., 2009), k = 60:
              score = 1/(60 + rank_bm25) + 1/(60 + rank_other). No weights tuned.
  Ties (e.g. the many products with the same PageRank) share an average rank.
Step 7. Compare each ranking with the saved rankings of E-GEO's six AI judges (file
  names: gpt5, gpt41, claude, gemini, deepseek, llama) using Kendall's tau-b over the 10
  products, averaged over queries. Judges are also compared with each other, which shows
  how much agreement is possible at all. A judge's ranking is used only when it is a full
  ordering of the 10 products.
"""
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, rankdata, wilcoxon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from geo21.egeo import bm25_from_stats, format_product, load_test  # noqa: E402
from geo21.text_ranking import tokenize  # noqa: E402

OUT = ROOT / "results" / "p1"
JUDGES = ["gpt5", "gpt41", "claude", "gemini", "deepseek", "llama"]
RRF_K = 60


def load_judges():
    out, used = {}, {}
    for j in JUDGES:
        raw = json.load(open(ROOT / f"data/egeo/data/initial_ranking/test_initial_ranking_{j}.json"))
        out[j] = {}
        for q, v in raw.items():
            try:
                rk = v["results"]["ranking"]
            except (KeyError, TypeError):
                continue
            if sorted(rk) == list(range(1, 11)):
                pos = np.empty(10)
                pos[np.array(rk) - 1] = np.arange(1, 11)  # pos[i] = judge's rank of product i
                out[j][q] = pos
        used[j] = len(out[j])
    return out, used


def main():
    data, sel = load_test()
    pr = pd.read_csv(OUT / "product_pagerank.csv", dtype={"parent_asin": str}).set_index("parent_asin")

    toks = {}
    for q in data:
        for p in data[q]["products"]:
            toks.setdefault(p["product_id"], tokenize(format_product(p)))
    N = len(toks)
    avgdl = sum(len(t) for t in toks.values()) / N
    df = {}
    for t in toks.values():
        for term in set(t):
            df[term] = df.get(term, 0) + 1

    judges, used = load_judges()
    rows, sys_ranks = [], {}
    for q in sorted(data, key=int):
        prods = data[q]["products"]
        ids = [p["product_id"] for p in prods]
        s = {"bm25": bm25_from_stats(tokenize(data[q]["query"]), [toks[i] for i in ids], N, df, avgdl, 0.9, 0.4),
             "pagerank": pr.loc[ids, "pagerank"].to_numpy(),
             "popularity": pr.loc[ids, "n_ratings_2023"].to_numpy(dtype=float)}
        rk = {k: rankdata(-v, method="average") for k, v in s.items()}  # 1 = best
        s["bm25+pagerank"] = 1 / (RRF_K + rk["bm25"]) + 1 / (RRF_K + rk["pagerank"])
        s["bm25+popularity"] = 1 / (RRF_K + rk["bm25"]) + 1 / (RRF_K + rk["popularity"])
        for k in ("bm25+pagerank", "bm25+popularity"):
            rk[k] = rankdata(-s[k], method="average")
        sys_ranks[q] = rk
        for name, r in rk.items():
            for j in JUDGES:
                if q in judges[j]:
                    tau = kendalltau(r, judges[j][q]).statistic  # tau-b, handles ties
                    rows.append(dict(qid=q, system=name, judge=j, tau=tau,
                                     judge_top_rank_by_system=r[int(np.argmin(judges[j][q]))]))
    per = pd.DataFrame(rows)
    per.to_csv(OUT / "classic_vs_judges_per_query.csv", index=False)

    jrows = []
    for a, b in combinations(JUDGES, 2):
        for q in judges[a].keys() & judges[b].keys():
            jrows.append(dict(qid=q, judge_a=a, judge_b=b, tau=kendalltau(judges[a][q], judges[b][q]).statistic))
    jj = pd.DataFrame(jrows)
    jj.to_csv(OUT / "judge_vs_judge_per_query.csv", index=False)

    table = per.pivot_table(index="system", columns="judge", values="tau", aggfunc="mean")[JUDGES]
    table["mean_over_judges"] = table.mean(axis=1)
    table.to_csv(OUT / "classic_vs_judges_tau.csv")
    jt = jj.groupby(["judge_a", "judge_b"]).tau.agg(["mean", "size"]).reset_index()
    jt.to_csv(OUT / "judge_vs_judge_tau.csv", index=False)

    # Is BM25's agreement above zero, and does adding PageRank/popularity change it? (per judge)
    tests = []
    for j in JUDGES:
        x = per[per.judge == j].pivot(index="qid", columns="system", values="tau")
        tests.append(dict(judge=j, n=len(x), bm25_mean=x["bm25"].mean(),
                          p_bm25_vs_zero=wilcoxon(x["bm25"].dropna()).pvalue,
                          diff_bm25pr=(x["bm25+pagerank"] - x["bm25"]).mean(),
                          p_bm25pr=wilcoxon(x["bm25+pagerank"], x["bm25"]).pvalue,
                          diff_bm25pop=(x["bm25+popularity"] - x["bm25"]).mean(),
                          p_bm25pop=wilcoxon(x["bm25+popularity"], x["bm25"]).pvalue,
                          bm25_puts_judge_top_in_top3=(per[(per.judge == j) & (per.system == "bm25")]
                                                       .judge_top_rank_by_system <= 3).mean()))
    tests = pd.DataFrame(tests)
    tests.to_csv(OUT / "classic_vs_judges_tests.csv", index=False)

    json.dump({"judge_rankings_used": used, "rrf_k": RRF_K}, open(OUT / "classic_vs_judges_setup.json", "w"), indent=2)
    pd.set_option("display.width", 250)
    print("judge rankings used:", used)
    print(table.round(4).to_string())
    print(jt.round(4).to_string(index=False))
    print("judge-vs-judge overall mean tau:", round(jj.tau.mean(), 4))
    print(tests.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
