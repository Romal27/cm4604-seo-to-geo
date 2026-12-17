"""Program 2, part F: second, independent check of our own experiment, and extra analyses.

1. Recompute every judge's mean rank change from the RAW model text, without the p2 helpers
   (own JSON regex, own product orders, own target lookup) and compare with own_judge_summary.csv.
2. GEO beyond plain rewriting: V2 minus V3 per query, on all queries and on queries where V3's
   length is within 5% / 20% of V2's.
3. Position bias: the target's mean V0 position by where it was shown (slots 1-3, 4-7, 8-10).
4. Flags: how much of each drop comes from calls where the judge newly flagged the target.
5. Fact check: V2 vs V3 unsupported share, and whether judges reward unsupported content.
Writes results/p2/own/own_extra_*.csv and prints everything.
"""
import glob
import json
import random
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

ROOT = Path(__file__).resolve().parents[1]
O = ROOT / "results/p2/own"
sel = json.load(open(ROOT / "data/egeo/data/test_selected_products.json"))
qids = json.load(open(O / "sample_qids.json"))


def order(q, k):
    idx = list(range(10))
    if k:
        random.Random(f"21-{q}-{k}").shuffle(idx)
    return idx


# 1. independent recomputation
pos = {}
for f in glob.glob(str(O / "judge_*.jsonl")):
    if f.endswith(".errors.jsonl"):
        continue
    for line in open(f):
        r = json.loads(line)
        raw = re.sub(r"<think>.*?</think>|<\|channel>.*?<channel\|>", "", r["raw"], flags=re.S)
        m = re.search(r'"ranking"\s*:\s*\[([^\]]*)\]', raw)
        if not m:
            continue
        rk = [int(x) for x in re.findall(r"\d+", m.group(1))]
        if sorted(rk) != list(range(1, 11)):
            continue
        shown = order(r["qid"], r["order_k"]).index(sel[r["qid"]]["ind"]) + 1
        pos[(r["judge"], r["qid"], r["variant"], r["order_k"])] = rk.index(shown) + 1
summ = pd.read_csv(O / "own_judge_summary.csv")
rows = []
for j in sorted({k[0] for k in pos}):
    for v in ["V1", "V1q", "V2", "V3"]:
        per = [np.mean(d) for q in qids
               if (d := [pos[(j, q, "V0", k)] - pos[(j, q, v, k)] for k in range(3)
                         if (j, q, "V0", k) in pos and (j, q, v, k) in pos])]
        mine = float(np.mean(per))
        theirs = float(summ[(summ.judge == j) & (summ.variant == v)].mean_improvement.iloc[0])
        rows.append({"judge": j, "variant": v, "independent": mine, "pipeline": theirs, "match": abs(mine - theirs) < 1e-9})
chk = pd.DataFrame(rows)
print(f"parsed calls: {len(pos)}\n", chk.to_string(index=False))
assert chk.match.all(), "independent recomputation disagrees"

# 2-4 on the pipeline's per-call table
m = pd.read_csv(O / "own_judge_per_call.csv", dtype={"qid": str})
rw = {json.loads(l)["qid"]: json.loads(l) for l in open(O / "rewrites.jsonl")}
ratio = pd.Series({q: r["V3_ratio"] for q, r in rw.items()})
perq = m.groupby(["judge", "variant", "qid"]).improvement.mean().unstack("variant")
out = []
for j in perq.index.get_level_values(0).unique():
    t = perq.loc[j]
    for name, lim in [("all", 9), ("V3 within 20%", .20), ("V3 within 5%", .05)]:
        s = t[(abs(ratio[t.index] - 1) <= lim).values]
        d = (s.V2 - s.V3).dropna()
        out.append({"judge": j, "subset": name, "n": len(s), "V2": s.V2.mean(), "V3": s.V3.mean(),
                    "V2_minus_V3": d.mean(), "wilcoxon_p": wilcoxon(d[d != 0]).pvalue})
geo = pd.DataFrame(out)
geo.to_csv(O / "own_extra_v2_vs_v3.csv", index=False)
print(geo.round(4).to_string(index=False))

m["shown"] = [json.loads(o).index(sel[q]["ind"]) + 1 for o, q in zip(m.order, m.qid)]
pb = m[m.variant == "V0"].groupby(["judge", pd.cut(m.shown, [0, 3, 7, 10])], observed=True).target_pos.mean().unstack()
pb.to_csv(O / "own_extra_position_bias.csv")
print("mean V0 target position by shown slot\n", pb.round(2))

v0f = m[m.variant == "V0"][["judge", "qid", "order_k", "target_flagged"]].rename(columns={"target_flagged": "v0_flag"})
x = m[m.variant != "V0"].merge(v0f, on=["judge", "qid", "order_k"])
x["newflag"] = (x.target_flagged == True) & (x.v0_flag == False)  # noqa: E712
fl = x.groupby(["judge", "variant"]).apply(lambda g: pd.Series({
    "newly_flagged": g.newflag.mean(), "change_if_newly_flagged": g[g.newflag].improvement.mean(),
    "change_if_not": g[~g.newflag].improvement.mean()}), include_groups=False)
fl.to_csv(O / "own_extra_flags.csv")
print(fl.round(3))

# 5. fact check
N = pd.DataFrame([json.loads(l) for l in open(O / "nli.jsonl")])
p = N.pivot(index="qid", columns="variant", values="unsupported_share")
d = p.V2 - p.V3
print(f"unsupported share V0 {p.V0.mean():.4f} V2 {p.V2.mean():.4f} V3 {p.V3.mean():.4f}; "
      f"V2-V3 {d.mean():.4f}, Wilcoxon p {wilcoxon(d[d != 0]).pvalue:.2g}, V2 worse on {(d > 0).mean():.3f} of products")
for j in perq.index.get_level_values(0).unique():
    for v in ["V2", "V3"]:
        s = perq.loc[j][v]
        r = spearmanr(s, p.loc[s.index][v])
        print(f"{j} {v}: Spearman(rank gain, unsupported share) = {r.statistic:.3f} (p {r.pvalue:.2g})")
