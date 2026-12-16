"""Program 1, step 4: a link farm against PageRank, and trust-seeded PageRank as the defence.

Graph: SNAP web-Google (875,713 pages). For each of 20 target pages drawn at random,
we add a farm of m new pages (m = 10, 100, 1000) in one of two shapes:
  "one_way": every farm page links to the target (the simplest farm)
  "optimal": as above, and the target also links back to every farm page. Gyongyi and
             Garcia-Molina (2005, "Link spam alliances") show this keeps the rank inside
             the farm and is the best shape for a single target.
Then we recompute
  standard PageRank: random jump to any page, uniform (damping 0.85)
  trust-seeded PageRank (TrustRank-style, Gyongyi et al. 2004): random jump only to a
             seed set of trusted pages. We have no human-checked seed list, so as a proxy
             the seeds are the 1,000 highest-PageRank pages of the clean graph.
We record where the target ranks among the original 875,713 pages, before and after.
All runs: damping 0.85, stop when L1 change < n * 1e-12 (see step 2's tolerance trap).
"""
import gzip
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from geo21.pagerank import build_transition, pagerank  # noqa: E402

OUT = ROOT / "results" / "p1"
D = 0.85
TOL = 1e-12
SIZES = [10, 100, 1000]
N_TARGETS = 20
N_SEEDS = 1000


def load_graph():
    with gzip.open(ROOT / "data/web-Google.txt.gz", "rt") as f:
        arr = np.loadtxt((line for line in f if not line.startswith("#")), dtype=np.int64)
    node_ids = np.unique(arr)
    return np.searchsorted(node_ids, arr[:, 0]), np.searchsorted(node_ids, arr[:, 1]), node_ids


def add_farm(src, dst, n, target, m, shape):
    farm = np.arange(n, n + m)
    s = [src, farm]
    t = [dst, np.full(m, target)]
    if shape == "optimal":
        s.append(np.full(m, target))
        t.append(farm)
    return np.concatenate(s), np.concatenate(t), n + m


def position(x, target, n_orig):
    """1-based rank of the target among the original pages (ties: pages strictly above + 1)."""
    return int(np.sum(x[:n_orig] > x[target]) + 1)


def run(src, dst, n, seeds_mask=None):
    M, dangling = build_transition(src, dst, n)
    p = None
    if seeds_mask is not None:
        p = np.zeros(n)
        p[:len(seeds_mask)][seeds_mask] = 1.0
    # Trust runs start from the seed vector, so unreachable pages are exactly 0 (see pagerank.py).
    x, it, _ = pagerank(M, dangling, d=D, p=p, tol=TOL, max_iter=10000, x0=p)
    return x, it


def main():
    src, dst, node_ids = load_graph()
    n0 = len(node_ids)
    t = time.time()
    base, it_b = run(src, dst, n0)
    seeds = np.zeros(n0, dtype=bool)
    seeds[np.argsort(-base, kind="stable")[:N_SEEDS]] = True
    base_trust, it_t = run(src, dst, n0, seeds)
    print(f"clean graph: PageRank {it_b} rounds, trust {it_t} rounds, {time.time() - t:.1f}s; "
          f"pages with zero trust: {(base_trust == 0).sum()}")
    np.save(OUT / "linkfarm_base_pr.npy", base)
    np.save(OUT / "linkfarm_base_trust.npy", base_trust)

    rng = np.random.default_rng(21)
    # Targets: random pages that are not themselves seeds.
    targets = rng.choice(np.flatnonzero(~seeds), N_TARGETS, replace=False)
    rows = []
    for k, tg in enumerate(targets):
        for shape in ("one_way", "optimal"):
            for m in SIZES:
                s2, d2, n2 = add_farm(src, dst, n0, tg, m, shape)
                x, it1 = run(s2, d2, n2)
                y, it2 = run(s2, d2, n2, seeds)
                rows.append(dict(target=int(node_ids[tg]), target_index=int(tg), shape=shape, farm_size=m,
                                 pr_before=base[tg], pr_after=x[tg], pr_ratio=x[tg] / base[tg],
                                 pos_before=position(base, tg, n0), pos_after=position(x, tg, n0),
                                 trust_before=base_trust[tg], trust_after=y[tg],
                                 trust_pos_before=position(base_trust, tg, n0), trust_pos_after=position(y, tg, n0),
                                 farm_pr_share=float(x[n0:].sum()), farm_trust_share=float(y[n0:].sum()),
                                 rounds_pr=it1, rounds_trust=it2))
        print(f"target {k + 1}/{N_TARGETS} done, {time.time() - t:.0f}s", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "linkfarm_per_target.csv", index=False)
    summ = (df.groupby(["shape", "farm_size"])
              .agg(targets=("target", "size"),
                   median_pos_before=("pos_before", "median"), median_pos_after=("pos_after", "median"),
                   best_pos_after=("pos_after", "min"),
                   share_top1000=("pos_after", lambda v: (v <= 1000).mean()),
                   median_pr_ratio=("pr_ratio", "median"),
                   zero_trust_before=("trust_before", lambda v: (v == 0).sum()),
                   zero_trust_after=("trust_after", lambda v: (v == 0).sum()),
                   median_trust_pos_before=("trust_pos_before", "median"),
                   median_trust_pos_after=("trust_pos_after", "median"))
              .reset_index())
    summ.to_csv(OUT / "linkfarm_summary.csv", index=False)
    json.dump({"pages": n0, "seeds": N_SEEDS, "rounds_pr": it_b, "rounds_trust": it_t,
               "zero_trust_pages": int((base_trust == 0).sum()), "targets": [int(node_ids[t]) for t in targets]},
              open(OUT / "linkfarm_setup.json", "w"), indent=2)
    pd.set_option("display.width", 250)
    print(summ.to_string(index=False))


if __name__ == "__main__":
    main()
