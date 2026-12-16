"""Program 1, step 1: the ranking ladder on BEIR SciFact, plus checks of our BM25
against rank_bm25 and bm25s on identical tokens.

Outputs (results/p1/):
  ladder.csv          nDCG@10, MAP@100, Recall@100 for every ranker
  bm25_check.csv      agreement between our BM25 and the libraries
  bm25_sweep.csv      nDCG@10 over a grid of k1 and b
  runs/*.trec         every ranking, in TREC run format, top 1000
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import bm25s
import numpy as np
import pandas as pd
import pytrec_eval
from rank_bm25 import BM25Okapi
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from geo21.text_ranking import (Index, score_bm25, score_coordination,  # noqa: E402
                                score_sparck_jones, score_tfidf, tokenize, top_k)

OUT = ROOT / "results" / "p1"
(OUT / "runs").mkdir(parents=True, exist_ok=True)
K = 1000
METRICS = {"ndcg_cut_10", "map_cut_100", "recall_100"}


def load():
    c = pd.read_parquet(ROOT / "data/scifact/corpus/corpus-00000-of-00001.parquet")
    q = pd.read_parquet(ROOT / "data/scifact/queries/queries-00000-of-00001.parquet")
    qr = pd.read_csv(ROOT / "data/scifact-qrels/test.tsv", sep="\t", dtype=str)
    qrels: dict[str, dict[str, int]] = {}
    for r in qr.itertuples(index=False):
        qrels.setdefault(r[0], {})[r[1]] = int(r[2])
    q = q[q["_id"].isin(qrels)].reset_index(drop=True)
    # Title and abstract joined into one text, the usual "flat" setting.
    texts = (c["title"].fillna("") + " " + c["text"].fillna("")).tolist()
    return c["_id"].tolist(), texts, q["_id"].tolist(), q["text"].tolist(), qrels


def evaluate(run, qrels):
    ev = pytrec_eval.RelevanceEvaluator(qrels, METRICS)
    per_q = ev.evaluate(run)
    # Queries with no retrieved documents count as zero, as trec_eval -c does.
    res = {}
    for m in METRICS:
        vals = [per_q.get(qid, {}).get(m, 0.0) for qid in qrels]
        res[m] = float(np.mean(vals))
    return res, per_q


def write_run(name, run):
    with open(OUT / "runs" / f"{name}.trec", "w") as f:
        for qid, docs in run.items():
            for rank, (d, s) in enumerate(sorted(docs.items(), key=lambda x: -x[1]), 1):
                f.write(f"{qid} Q0 {d} {rank} {s:.6f} {name}\n")


def main():
    doc_ids, texts, qids, qtexts, qrels = load()
    print(f"corpus={len(doc_ids)} queries={len(qids)} qrels={sum(len(v) for v in qrels.values())}")
    docs_tok = [tokenize(t) for t in texts]
    qs_tok = [tokenize(t) for t in qtexts]
    idx = Index(docs_tok)
    print(f"vocab={len(idx.postings)} avgdl={idx.avgdl:.2f}")

    rankers = {
        "a_coordination": lambda q: score_coordination(idx, q),
        "b_sparck_jones_1972": lambda q: score_sparck_jones(idx, q),
        "c_tfidf_cosine": lambda q: score_tfidf(idx, q),
        "d_own_bm25_robertson_k1.2_b0.75": lambda q: score_bm25(idx, q, 1.2, 0.75, "robertson"),
        "d_own_bm25_lucene_k0.9_b0.4": lambda q: score_bm25(idx, q, 0.9, 0.4, "lucene"),
    }
    rows, runs, score_cache = [], {}, {}
    for name, fn in rankers.items():
        run = {}
        for qid, qt in zip(qids, qs_tok):
            s = fn(qt)
            score_cache[(name, qid)] = s
            run[qid] = {doc_ids[i]: v for i, v in top_k(s, K)}
        runs[name] = run
        write_run(name, run)
        m, _ = evaluate(run, qrels)
        rows.append({"ranker": name, **m})
        print(name, {k: round(v, 4) for k, v in m.items()})

    # ---- Library BM25 on the very same tokens ----
    # rank_bm25 (BM25Okapi): Robertson IDF, negative IDF replaced by 0.25 * mean IDF.
    rb = BM25Okapi(docs_tok, k1=1.2, b=0.75)
    # bm25s, Lucene IDF
    retr = bm25s.BM25(k1=0.9, b=0.4, method="lucene")
    retr.index(docs_tok, show_progress=False)
    lib = {"e_rank_bm25_okapi_k1.2_b0.75": {}, "e_bm25s_lucene_k0.9_b0.4": {}}
    checks = []
    for qid, qt in zip(qids, qs_tok):
        s_rb = np.asarray(rb.get_scores(qt))
        s_bs = np.asarray(retr.get_scores(qt))
        lib["e_rank_bm25_okapi_k1.2_b0.75"][qid] = {doc_ids[i]: v for i, v in top_k(s_rb, K)}
        lib["e_bm25s_lucene_k0.9_b0.4"][qid] = {doc_ids[i]: v for i, v in top_k(s_bs, K)}
        own_r = score_cache[("d_own_bm25_robertson_k1.2_b0.75", qid)]
        own_l = score_cache[("d_own_bm25_lucene_k0.9_b0.4", qid)]
        # bm25s, like Lucene, leaves out the constant factor (k1 + 1) from the numerator.
        # Dividing our score by (k1 + 1) = 1.9 puts both on the same scale; rankings are unaffected.
        for lname, own, other in (("rank_bm25", own_r, s_rb), ("bm25s", own_l / 1.9, s_bs)):
            t_own = [i for i, _ in top_k(own, 10)]
            t_lib = [i for i, _ in top_k(other, 10)]
            mask = (own != 0) | (other != 0)
            rho = spearmanr(own[mask], other[mask]).statistic if mask.sum() > 2 else np.nan
            checks.append({"library": lname, "qid": qid,
                           "max_abs_diff": float(np.max(np.abs(own - other))),
                           "top10_identical": t_own == t_lib,
                           "top10_overlap": len(set(t_own) & set(t_lib)) / max(1, len(t_lib)),
                           "spearman_nonzero": rho})
    for name, run in lib.items():
        runs[name] = run
        write_run(name, run)
        m, _ = evaluate(run, qrels)
        rows.append({"ranker": name, **m})
        print(name, {k: round(v, 4) for k, v in m.items()})

    ck = pd.DataFrame(checks)
    summary = ck.groupby("library").agg(
        queries=("qid", "count"), max_abs_score_diff=("max_abs_diff", "max"),
        share_top10_identical=("top10_identical", "mean"),
        mean_top10_overlap=("top10_overlap", "mean"),
        min_spearman=("spearman_nonzero", "min")).reset_index()
    summary.to_csv(OUT / "bm25_check.csv", index=False)
    print(summary.to_string(index=False))

    # ---- k1 / b sweep for our BM25 (Lucene IDF) ----
    sweep = []
    for k1 in [0.6, 0.9, 1.2, 1.5, 2.0]:
        for b in [0.0, 0.25, 0.4, 0.5, 0.75, 1.0]:
            run = {qid: {doc_ids[i]: v for i, v in top_k(score_bm25(idx, qt, k1, b, "lucene"), K)}
                   for qid, qt in zip(qids, qs_tok)}
            m, _ = evaluate(run, qrels)
            sweep.append({"k1": k1, "b": b, **m})
    pd.DataFrame(sweep).to_csv(OUT / "bm25_sweep.csv", index=False)

    pd.DataFrame(rows).to_csv(OUT / "ladder.csv", index=False)
    json.dump({"corpus": len(doc_ids), "queries": len(qids), "vocab": len(idx.postings),
               "avgdl": idx.avgdl}, open(OUT / "corpus_stats.json", "w"), indent=2)


if __name__ == "__main__":
    main()
