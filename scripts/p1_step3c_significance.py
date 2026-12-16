"""Step 3: paired Wilcoxon tests on the target's rank for query-blind stuffing."""
import pandas as pd
from scipy.stats import wilcoxon

d = pd.read_csv("results/p1/stuffing_per_query.csv", dtype={"qid": str})
rows = []
for scope in ["global", "local"]:
    for k1, b in [(0.9, 0.4), (1.2, 0.75)]:
        x = d[(d.scope == scope) & (d.k1 == k1) & (d["mode"] == "blind")].pivot(index="qid", columns="r", values="rank")
        for a, c in [(0, 1), (0, 8), (8, 16), (4, 16)]:
            diff = x[c] - x[a]
            rows.append(dict(scope=scope, k1=k1, b=b, from_r=a, to_r=c,
                             mean_rank_from=x[a].mean(), mean_rank_to=x[c].mean(),
                             n_up=int((diff < 0).sum()), n_down=int((diff > 0).sum()),
                             wilcoxon_p=wilcoxon(x[a], x[c]).pvalue))
out = pd.DataFrame(rows)
out.to_csv("results/p1/stuffing_significance.csv", index=False)
print(out.to_string(index=False))
