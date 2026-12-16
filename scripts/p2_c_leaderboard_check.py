"""Program 2, part C (free): the same alignment check on E-GEO's LEADERBOARD_RESULTS.

Each file test_ranked_{optimizer}(opt)_{ranker}(rank).json holds, per test query, the
optimizer model's rewrite of the target ("simple" prompt) and the ranker's improvement.
A row counts as misaligned when fewer than half of the target title's first four
processed words appear in the rewrite (the same title test as part A, which separated
the two groups cleanly there: about 0.96-0.98 against 0.05-0.07).
We compare E-GEO's leaderboard.json with the mean recomputed on all rows and on
aligned rows only.
"""
import glob
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from geo21.egeo import load_test  # noqa: E402
from geo21.text_ranking import tokenize  # noqa: E402

LB = ROOT / "data/egeo/results/LEADERBOARD_RESULTS"
data, sel = load_test()
board = json.load(open(LB / "leaderboard.json"))
rows = []
for f in sorted(glob.glob(str(LB / "test_ranked_*(rank).json"))):
    opt, rk = re.search(r"test_ranked_(.+)\(opt\)_(.+)\(rank\)\.json", f).groups()
    items = json.load(open(f))
    imp, ok = [], []
    for it in items:
        if "optimized_product" not in it or it.get("improvement") is None:
            continue
        q = str(it["query_id"]); ti = it["rand_idx"]
        w = set(tokenize(str(it["optimized_product"])))
        h = tokenize(data[q]["products"][ti]["title"])[:4]
        imp.append(float(it["improvement"])); ok.append(np.mean([a in w for a in h]) >= 0.5)
    imp, ok = np.array(imp), np.array(ok)
    e = board.get(opt, {}).get(rk, {})
    rows.append(dict(optimizer=opt, ranker=rk, egeo_mean=e.get("mean"), egeo_n=e.get("n"), n=len(imp),
                     mean_all=imp.mean(), n_misaligned=int((~ok).sum()), mean_aligned=imp[ok].mean(),
                     mean_misaligned=imp[~ok].mean() if (~ok).any() else np.nan))
t = pd.DataFrame(rows)
t.to_csv(ROOT / "results/p2/leaderboard_check.csv", index=False)
pd.set_option("display.width", 250)
print(t.round(3).to_string(index=False))
