"""Program 2, part A (free): re-analyse E-GEO's released rewrite results.

E-GEO released, for 16 prompt styles, GPT-4.1's rewrite of each test target and six AI
judges' rankings before and after (results/INITIAL_PROMPT_RESULTS/<style>/<judge>/
test_results.csv). We
 1. re-compute each judge's mean rank improvement from the raw rankings and compare it
    with E-GEO's statistics.txt;
 2. check that each rewrite describes its own target product. For every row we measure
    word overlap (Jaccard of processed word sets) between the rewrite and (a) its own
    target and (b) the targets of the rows just before and after it in the file. A row is
    "aligned" when its own target overlaps at least as much as either neighbour's;
 3. re-compute the means on aligned rows only;
 4. score the same rewrites with our BM25 (Program 1, k1 0.9, b 0.4, collection statistics
    from all 17,008 products, updated for the rewritten target) and compare BM25's rank
    change with the judges'.
"""
import ast
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from geo21.egeo import bm25_from_stats, format_product, load_test, rank_of  # noqa: E402
from geo21.text_ranking import tokenize  # noqa: E402

RES = ROOT / "data/egeo/results/INITIAL_PROMPT_RESULTS"
OUT = ROOT / "results/p2"
OUT.mkdir(parents=True, exist_ok=True)
JUDGES = ["Claude", "DeepSeek", "GPT-4.1", "GPT-5", "Gemini", "LLaMA 4 Maverick"]


def jac(a, b):
    return len(a & b) / len(a | b) if a | b else 0.0


def improvement(row):
    try:
        o = ast.literal_eval(row.optimized_ranking)["ranking"]
        i = ast.literal_eval(row.initial_ranking)["ranking"]
        t = row.rand_idx + 1
        return i.index(t) - o.index(t)  # positive = moved up
    except Exception:
        return np.nan


def main():
    data, sel = load_test()
    toks = {}
    for q in data:
        for p in data[q]["products"]:
            toks.setdefault(p["product_id"], tokenize(format_product(p)))
    N = len(toks)
    total = sum(len(t) for t in toks.values())
    df = Counter()
    for t in toks.values():
        df.update(set(t))

    styles = sorted(p.name for p in RES.iterdir() if p.is_dir())

    # Pass 1: alignment flags per style. Storytelling rewrites share few words with the
    # original, so word overlap is a weak test there; the final "misaligned" set is the
    # queries flagged in at least half of the other 15 styles, applied to every style.
    flags = {}
    for style in styles:
        base = pd.read_csv(RES / style / "GPT-4.1" / "test_results.csv")
        tgt = [set(toks[data[str(r.query_id)]["products"][r.rand_idx]["product_id"]]) for r in base.itertuples()]
        rw = [set(tokenize(str(x))) for x in base.optimized_product]
        own = np.array([jac(rw[k], tgt[k]) for k in range(len(base))])
        prev = np.array([jac(rw[k], tgt[k - 1]) if k > 0 else 0 for k in range(len(base))])
        nxt = np.array([jac(rw[k], tgt[k + 1]) if k + 1 < len(base) else 0 for k in range(len(base))])
        flags[style] = pd.DataFrame({"qid": base.query_id, "file_row": np.arange(len(base)), "own": own,
                                     "prev": prev, "next": nxt,
                                     "flag": own < np.maximum(prev, nxt)}).set_index("qid")
    votes = sum(flags[s_].flag.astype(int) for s_ in styles if s_ != "storytelling")
    n_vote = len(styles) - 1
    misaligned = set(votes.index[votes >= n_vote / 2])
    al_table = pd.DataFrame({"votes": votes, "misaligned": votes.index.isin(misaligned)})
    al_table.to_csv(OUT / "released_alignment.csv")
    print(f"misaligned by consensus: {len(misaligned)} queries; vote counts: "
          f"{votes.value_counts().sort_index().to_dict()}")

    summary, rows_all = [], []
    for style in styles:
        frames = {j: pd.read_csv(RES / style / j / "test_results.csv") for j in JUDGES}
        base = frames["GPT-4.1"]
        # the rewrite text and target must be identical in every judge's file
        for j, f in frames.items():
            m = base.merge(f, on="query_id", suffixes=("", "_j"))
            assert (m.optimized_product == m.optimized_product_j).all() and (m.rand_idx == m.rand_idx_j).all(), (style, j)

        al = {q: q not in misaligned for q in base.query_id}
        own_flag = flags[style].flag.to_dict()

        # 4. BM25 before and after, for each query
        bm = {}
        for r in base.itertuples():
            q = str(r.query_id)
            ids = [p["product_id"] for p in data[q]["products"]]
            cand = [toks[i] for i in ids]
            qt = tokenize(data[q]["query"])
            s0 = bm25_from_stats(qt, cand, N, {t: df[t] for t in set(qt)}, total / N, 0.9, 0.4)
            old, new = cand[r.rand_idx], tokenize(str(r.optimized_product))
            cand2 = list(cand); cand2[r.rand_idx] = new
            df2 = {t: df[t] - (t in set(old)) + (t in set(new)) for t in set(qt)}
            s1 = bm25_from_stats(qt, cand2, N, df2, (total - len(old) + len(new)) / N, 0.9, 0.4)
            bm[r.query_id] = (rank_of(s0, r.rand_idx), rank_of(s1, r.rand_idx), len(new) / max(1, len(old)))

        for j, f in frames.items():
            st = open(RES / style / j / "statistics.txt").read()
            stat_mean = float(re.search(r"mean: (-?[\d.]+)", st).group(1))
            imp = f.apply(improvement, axis=1)
            both = imp.notna() & f.improvement.notna()
            n_disagree = int((np.abs(imp[both] - f.improvement[both]) > 1e-9).sum())
            n_extra = int((imp.notna() & f.improvement.isna()).sum())  # E-GEO left these out
            ok = imp.notna() & f.improvement.notna()  # use exactly E-GEO's rows
            a = f.query_id.map(al).astype(bool)
            for r, v, keep in zip(f.itertuples(), imp, ok):
                if keep:
                    b0, b1, lr = bm[r.query_id]
                    rows_all.append(dict(style=style, judge=j, qid=r.query_id, judge_gain=v, aligned=al[r.query_id],
                                         flag_this_style=bool(own_flag[r.query_id]), bm25_before=b0, bm25_after=b1,
                                         bm25_gain=b0 - b1, length_ratio=lr))
            summary.append(dict(style=style, judge=j, n=int(ok.sum()), stat_mean=stat_mean,
                                recomputed_mean=imp[ok].mean(), n_disagree=n_disagree, n_extra_parsable=n_extra, n_aligned=int((ok & a).sum()),
                                aligned_mean=imp[ok & a].mean(), misaligned_mean=imp[ok & ~a].mean()))
        print(f"{style}: flagged in this style {int(flags[style].flag.sum())}; dropped {sum(not v for v in al.values())}", flush=True)

    per = pd.DataFrame(rows_all)
    per.to_csv(OUT / "released_per_query.csv", index=False)
    s = pd.DataFrame(summary)
    s.to_csv(OUT / "released_summary.csv", index=False)
    pd.set_option("display.width", 250)
    print(s.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
