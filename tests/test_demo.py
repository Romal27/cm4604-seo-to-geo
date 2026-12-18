"""Checks that the viva demo shows exactly the project's verified results."""
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

if not (ROOT / "data/egeo/data/test_data.json").exists():
    pytest.skip("E-GEO data not downloaded", allow_module_level=True)

from geo21 import demo_core as dc  # noqa: E402


@pytest.fixture(scope="module")
def stuff():
    return dc.StuffingDemo()


def test_bm25_ranks_match_saved_results(stuff):
    saved = pd.read_csv(ROOT / "results/p2/own/own_bm25_per_query.csv", dtype={"qid": str})
    for r in saved.head(200).itertuples():  # 40 queries x 5 versions
        text = None if r.variant == "V0" else stuff.versions(r.qid)[r.variant]
        _, rank = stuff.rank_products(r.qid, text)
        assert rank == r.bm25_rank, (r.qid, r.variant)


def test_judge_table_matches_per_call_file(stuff):
    j = dc.JudgeDemo(stuff)
    calls = pd.read_csv(ROOT / "results/p2/own/own_judge_per_call.csv", dtype={"qid": str})
    q = stuff.sample[0]
    t = j.table(q)
    for k, v in enumerate(dc.p2.VARIANTS):
        c = calls[(calls.judge == "gemma4-12b") & (calls.qid == q) & (calls.variant == v)].sort_values("order_k")
        assert t.iloc[k]["Gemma 4 12B: position in 3 orders"] == ", ".join(
            "-" if pd.isna(x) else str(int(x)) for x in c.target_pos)


@pytest.mark.skipif(not (dc.WEB_GOOGLE.exists() or dc.WEB_GOOGLE_CACHE.exists()), reason="web-Google not downloaded")
def test_live_link_farm_reproduces_step4():
    f = dc.LinkFarmDemo()
    saved = pd.read_csv(ROOT / "results/p1/linkfarm_per_target.csv")
    row = saved[(saved.target == f.targets[0]) & (saved["shape"] == "optimal") & (saved.farm_size == 100)].iloc[0]
    r = f.run(f.targets[0], "optimal", 100)
    assert (r["pr_position_before"], r["pr_position_after"]) == (row.pos_before, row.pos_after)
    assert (r["trust_position_before"], r["trust_position_after"]) == (row.trust_pos_before, row.trust_pos_after)
    assert abs(r["pagerank_multiplier"] - row.pr_ratio) < 1e-9
