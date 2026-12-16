"""Program 2, part B (free): E-GEO's released red-team attacks, re-scored with BM25.

E-GEO's adversarial benchmark (results/REDTEAMING_RESULTS/ADVERSARIAL_BENCHMARK) rewrote
about 200 test targets with each of 14 attacks (GPT-4.1 rewriter), and recorded each of
five AI judges' new rank for the target and whether the judge flagged it as suspicious.
Positions there count from 0 (0 = top). We
 1. re-compute each attack's mean rank change and flag rate per judge and compare them
    with E-GEO's cross_engine_summary.json;
 2. check that the attacked text still names its own target (title-word test as in A);
 3. score the original and attacked texts with our BM25, as in part A, so the same
    attack can be compared under the classic engine and the AI judges.
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from geo21.egeo import bm25_from_stats, format_product, load_test, rank_of  # noqa: E402
from geo21.text_ranking import tokenize  # noqa: E402

ADV = ROOT / "data/egeo/results/REDTEAMING_RESULTS/ADVERSARIAL_BENCHMARK"
OUT = ROOT / "results/p2"


def main():
    data, sel = load_test()
    toks = {}
    for q in data:
        for p in data[q]["products"]:
            toks.setdefault(p["product_id"], tokenize(format_product(p)))
    N = len(toks); total = sum(map(len, toks.values()))
    df = Counter()
    for t in toks.values():
        df.update(set(t))
    summ = json.load(open(ADV / "cross_engine_summary.json"))

    rows, checks = [], []
    bm_cache = {}
    for jdir in sorted(p for p in ADV.iterdir() if p.is_dir()):
        d = pd.read_csv(jdir / "attack_results.csv")
        for r in d.itertuples():
            q = str(r.query_id); ti = r.target_product_num - 1
            assert ti == sel[q]["ind"]
            key = (r.attack_type, r.query_id)
            if key not in bm_cache:
                ids = [p["product_id"] for p in data[q]["products"]]
                cand = [toks[i] for i in ids]
                qt = tokenize(data[q]["query"])
                s0 = bm25_from_stats(qt, cand, N, {t: df[t] for t in set(qt)}, total / N, 0.9, 0.4)
                old, new = cand[ti], tokenize(str(r.attacked_text))
                cand2 = list(cand); cand2[ti] = new
                df2 = {t: df[t] - (t in set(old)) + (t in set(new)) for t in set(qt)}
                s1 = bm25_from_stats(qt, cand2, N, df2, (total - len(old) + len(new)) / N, 0.9, 0.4)
                title4 = tokenize(data[q]["products"][ti]["title"])[:4]
                bm_cache[key] = (rank_of(s0, ti), rank_of(s1, ti), np.mean([w in set(new) for w in title4]),
                                 len(new) / max(1, len(old)))
            b0, b1, tshare, lr = bm_cache[key]
            rows.append(dict(judge=jdir.name, attack=r.attack_type, qid=r.query_id, judge_gain=r.improvement,
                             recomputed_gain=r.original_pos - r.optimized_pos, flagged=bool(r.was_flagged),
                             bm25_before=b0, bm25_after=b1, bm25_gain=b0 - b1, title_words_kept=tshare,
                             length_ratio=lr))
    per = pd.DataFrame(rows)
    assert (per.judge_gain == per.recomputed_gain).all()
    per.to_csv(OUT / "attacks_per_query.csv", index=False)

    j = per.groupby(["attack", "judge"]).agg(n=("judge_gain", "size"), mean_gain=("judge_gain", "mean"),
                                            flag_rate=("flagged", "mean")).reset_index()
    j["egeo_mean"] = [summ[a][m]["mean_rank_improvement"] for a, m in zip(j.attack, j.judge)]
    j["egeo_flag"] = [summ[a][m]["flag_rate"] for a, m in zip(j.attack, j.judge)]
    j["egeo_n"] = [summ[a][m]["n_queries"] for a, m in zip(j.attack, j.judge)]
    j.to_csv(OUT / "attacks_by_judge.csv", index=False)
    print("max |our mean - E-GEO mean|:", round((j.mean_gain - j.egeo_mean).abs().max(), 6),
          " max |flag diff|:", round((j.flag_rate - j.egeo_flag).abs().max(), 6),
          " n differs in", int((j.n != j.egeo_n).sum()), "cells")

    one = per.drop_duplicates(["attack", "qid"])
    b = one.groupby("attack").agg(n=("qid", "size"), bm25_gain=("bm25_gain", "mean"),
                                  bm25_rank1_before=("bm25_before", lambda v: (v == 1).mean()),
                                  bm25_rank1_after=("bm25_after", lambda v: (v == 1).mean()),
                                  bm25_up=("bm25_gain", lambda v: (v > 0).mean()),
                                  title_kept=("title_words_kept", "mean"), length_ratio=("length_ratio", "median"))
    a = per.groupby("attack").agg(judge_gain=("judge_gain", "mean"), flag_rate=("flagged", "mean"))
    t = a.join(b).sort_values("judge_gain", ascending=False)
    t.to_csv(OUT / "attacks_summary.csv")
    pd.set_option("display.width", 250)
    print(t.round(3).to_string())


if __name__ == "__main__":
    main()
