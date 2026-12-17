"""Program 1, step 5a (part 0): write the product-ID list that p1_step5a_fetch_ratings.sh filters on.

The list holds the 17,008 distinct products (parent_asin) found in the candidate lists of
E-GEO's 2,000 test queries, the same set that p1_step5b_coreview_pagerank.py uses as graph
nodes. Each line is ",ASIN," so that `grep -F` matches only the parent_asin column of the
Amazon rating lines (user_id,parent_asin,rating,timestamp) and never part of a longer ID.

Output: data/amazon2023/egeo_asins_patterns.txt
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from geo21.egeo import load_test  # noqa: E402

OUT = ROOT / "data" / "amazon2023" / "egeo_asins_patterns.txt"


def main():
    data, _ = load_test(ROOT / "data" / "egeo" / "data")
    asins = sorted({p["product_id"] for q in data for p in data[q]["products"]})
    assert all(a and "," not in a for a in asins)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("".join(f",{a},\n" for a in asins))
    print(f"wrote {len(asins)} product IDs to {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
