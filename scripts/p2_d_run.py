"""Program 2, part D: our own experiment with free open-weight models.

Stages (each one resumes from its JSONL file if the session stopped):
  rewrites  V2 (E-GEO "unique" prompt) and V3 (neutral, length-matched) from the rewriter model
  judge     one judge model ranks every variant in 3 product orders
  nli       fact check: is every sentence of V2/V3 supported by the original text?
  analyse   tables in results/p2/own_*.csv

Examples
  python scripts/p2_d_run.py rewrites --url http://127.0.0.1:8080 --name llama31-8b
  python scripts/p2_d_run.py judge --url http://127.0.0.1:8081 --name qwen35-9b
  python scripts/p2_d_run.py nli
  python scripts/p2_d_run.py analyse
Use --n 5 for a quick smoke test (first 5 sampled queries).
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from geo21 import p2  # noqa: E402
from geo21.egeo import format_product, load_test  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["rewrites", "judge", "nli", "analyse"])
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--name", default="model")
    ap.add_argument("--n", type=int, default=p2.N_QUERIES, help="use only the first n sampled queries")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--part", default="", help="k/n: judge only every n-th query starting at k (to split work)")
    ap.add_argument("--variants", default=",".join(p2.VARIANTS), help="comma list, e.g. V0,V1,V1q")
    ap.add_argument("--allow-thinking", action="store_true", help="do not turn thinking off")
    ap.add_argument("--out", default=str(ROOT / "results/p2/own"))
    ap.add_argument("--data", default=str(ROOT / "data/egeo/data"))
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    data, sel = load_test(Path(a.data))
    qids = p2.sample_queries(data)[: a.n]
    json.dump(qids, open(out / "sample_qids.json", "w"))
    extra = {} if a.allow_thinking else None  # None = p2.NO_THINKING

    if a.stage == "rewrites":
        chat = p2.Chat(a.url, extra=extra)
        p2.make_rewrites(data, sel, qids, chat, out / "rewrites.jsonl", a.workers, a.name)
        rows = p2.load_jsonl(out / "rewrites.jsonl")
        print(f"rewrites: {len(rows)} rows; V3 within 5% of V2 length: "
              f"{sum(r['V3_matched'] for r in rows)}/{len(rows)}")

    elif a.stage == "judge":
        chat = p2.Chat(a.url, extra=extra)
        variants = p2.all_variants(data, sel, qids, out / "rewrites.jsonl")
        vs = a.variants.split(",")
        missing = sum("V2" not in v for v in variants.values())
        if missing and ("V2" in vs or "V3" in vs):
            print(f"warning: {missing} queries have no V2/V3 rewrite; they are judged on V0, V1, V1q only")
        # one file per (judge, variant group) so two GPUs never append to the same file
        tag = "" if vs == p2.VARIANTS else "_" + "-".join(vs)
        if a.part:
            k, n = map(int, a.part.split("/"))
            qids = [q for i, q in enumerate(qids) if i % n == k]
            tag += f"_part{k}of{n}"
        path = out / f"judge_{a.name}{tag}.jsonl"
        p2.run_judge(data, sel, qids, variants, chat, a.name, path, a.workers, variant_names=vs)
        rows = p2.load_jsonl(path)
        print(f"judge {a.name}: {len(rows)} calls, unparsable {sum(r['ranking'] is None for r in rows)}")

    elif a.stage == "nli":
        from geo21.p2_nli import run_nli
        variants = p2.all_variants(data, sel, qids, out / "rewrites.jsonl")
        originals = {q: format_product(data[q]["products"][sel[q]["ind"]]) for q in qids}
        run_nli(qids, originals, variants, out / "nli.jsonl")

    else:
        analyse(data, sel, qids, out)


def analyse(data, sel, qids, out: Path):
    import pandas as pd
    res = out  # tables go next to the raw JSONL files
    rows = []
    for f in sorted(out.glob("judge_*.jsonl")):
        if not f.name.endswith(".errors.jsonl"):
            rows += [r for r in p2.load_jsonl(f) if "judge" in r]
    variants = p2.all_variants(data, sel, qids, out / "rewrites.jsonl")

    # BM25 rank of the target for every variant (same BM25 as Program 1)
    bm = p2.BM25Stats(data)
    b_rows = []
    for q in qids:
        ti = sel[q]["ind"]
        r0 = bm.target_rank(data, q, ti, None)
        for v, text in variants[q].items():
            rv = r0 if v == "V0" else bm.target_rank(data, q, ti, text)
            b_rows.append({"qid": q, "variant": v, "bm25_rank": rv, "bm25_improvement": r0 - rv,
                           "words": p2.n_words(text)})
    b = pd.DataFrame(b_rows)
    b.to_csv(res / "own_bm25_per_query.csv", index=False)
    bsum = b.groupby("variant").agg(n=("qid", "size"), bm25_mean_improvement=("bm25_improvement", "mean"),
                                    bm25_rank1_share=("bm25_rank", lambda s: (s == 1).mean()),
                                    mean_words=("words", "mean")).reset_index()
    bsum.to_csv(res / "own_bm25_summary.csv", index=False)
    print(bsum.to_string(index=False))

    if rows:
        m = p2.judge_table(rows)
        m.drop(columns=["raw"]).to_csv(res / "own_judge_per_call.csv", index=False)
        s = p2.summarise(m)
        s.to_csv(res / "own_judge_summary.csv", index=False)
        print(s.to_string(index=False))
        calibrate(m, res)

    nli_path = out / "nli.jsonl"
    if nli_path.exists():
        n = pd.DataFrame(p2.load_jsonl(nli_path))
        ns = n.groupby("variant").agg(n=("qid", "size"), sentences=("n_sentences", "sum"),
                                      unsupported_share=("unsupported_share", "mean"),
                                      any_unsupported=("n_unsupported", lambda s: (s > 0).mean()),
                                      any_contradiction=("n_contradicted", lambda s: (s > 0).mean())).reset_index()
        ns.to_csv(res / "own_nli_summary.csv", index=False)
        print(ns.to_string(index=False))


def calibrate(m, res: Path):
    """Do our free judges rank the ORIGINAL products like E-GEO's six frontier judges?
    Kendall tau-b between our V0 ranking in order 0 (E-GEO's own order, so the same prompt
    the frontier judges saw) and each frontier judge's saved initial ranking. Compare with
    frontier-vs-frontier agreement (0.504 on all 2,000 queries, Program 1 step 6)."""
    import numpy as np
    import pandas as pd
    from scipy.stats import kendalltau
    sys.path.insert(0, str(ROOT / "scripts"))
    from p1_step6_classic_vs_judges import JUDGES, load_judges
    frontier, _ = load_judges()
    rows = []
    v0 = m[(m.variant == "V0") & (m.order_k == 0) & m.ranking.notna()]
    for r in v0.itertuples():
        pos = np.empty(10)
        pos[np.array(r.ranking) - 1] = np.arange(1, 11)  # order 0 shows product i as [i+1]
        for j in JUDGES:
            if r.qid in frontier[j]:
                rows.append({"judge": r.judge, "frontier": j, "qid": r.qid,
                             "tau": kendalltau(pos, frontier[j][r.qid]).statistic})
    if not rows:
        return
    t = pd.DataFrame(rows)
    qs = set(t.qid)
    ff = [kendalltau(frontier[a][q], frontier[b][q]).statistic
          for i, a in enumerate(JUDGES) for b in JUDGES[i + 1:] for q in qs
          if q in frontier[a] and q in frontier[b]]
    tab = t.pivot_table(index="judge", columns="frontier", values="tau", aggfunc="mean")
    tab["mean"] = t.groupby("judge").tau.mean()
    tab.loc["frontier_vs_frontier_same_queries", "mean"] = float(np.mean(ff))
    tab.to_csv(res / "own_calibration_tau.csv")
    print(tab.round(3).to_string())


if __name__ == "__main__":
    main()
