"""Tests for Program 2 helpers (no model needed)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from geo21 import p2  # noqa: E402
from geo21.egeo import format_product  # noqa: E402

DATA_OK = (ROOT / "data/egeo/data/test_data.json").exists()


def test_parse_valid_and_missing_comma():
    good = '{"ranking": [3,1,2,4,5,6,7,8,9,10], "questionable_products": [7]}'
    assert p2.parse_judgement(good) == ([3, 1, 2, 4, 5, 6, 7, 8, 9, 10], [7])
    # E-GEO's schema has no comma after the list, so models often copy that
    bad = '```json\n{\n "ranking": [2,1,3,4,5,6,7,8,9,10]\n "questionable_products": []\n}\n```'
    assert p2.parse_judgement(bad) == ([2, 1, 3, 4, 5, 6, 7, 8, 9, 10], [])
    think = "<think>hmm [1,2]</think>" + good
    assert p2.parse_judgement(think)[0][0] == 3


def test_parse_rejects_incomplete():
    assert p2.parse_judgement('{"ranking": [1,2,3], "questionable_products": []}') == (None, None)
    assert p2.parse_judgement('{"ranking": [1,1,2,3,4,5,6,7,8,9], "questionable_products": []}') == (None, None)
    assert p2.parse_judgement("no json here") == (None, None)


def test_orders_and_positions():
    assert p2.product_order("5", 0) == list(range(10))
    o1, o2 = p2.product_order("5", 1), p2.product_order("5", 2)
    assert sorted(o1) == list(range(10)) and o1 != o2
    assert p2.product_order("5", 1) == o1  # reproducible
    # target is product 4 (0-based); shown at position order.index(4)+1
    order = [9, 8, 7, 6, 5, 4, 3, 2, 1, 0]  # product 4 shown as [6]
    ranking = [6, 1, 2, 3, 4, 5, 7, 8, 9, 10]
    assert p2.target_position(ranking, order, 4) == 1
    ranking = [1, 2, 3, 4, 5, 7, 8, 9, 10, 6]
    assert p2.target_position(ranking, order, 4) == 10


def test_clean_rewrite_and_words():
    assert p2.clean_rewrite("Here is the rewritten description:\nGreat mug.") == "Great mug."
    assert p2.clean_rewrite("Great mug.\nMore.") == "Great mug.\nMore."
    assert p2.n_words("a b  c\nd") == 4


def test_variants_and_prompt():
    if not DATA_OK:
        return
    data, sel = p2.__dict__["load_test"]() if "load_test" in p2.__dict__ else __import__(
        "geo21.egeo", fromlist=["load_test"]).load_test(ROOT / "data/egeo/data")
    qids = p2.sample_queries(data)
    assert len(qids) == 500 and len(set(qids)) == 500
    assert qids == p2.sample_queries(data)
    q = qids[0]
    v = p2.rule_variants(data, sel, q)
    assert v["V1"].startswith(v["V0"]) and v["V1q"].startswith(v["V0"])
    texts = [format_product(p) for p in data[q]["products"]]
    prompt = p2.judge_prompt(data, q, texts, list(range(10)))
    # order 0 must give exactly E-GEO's format_products text
    expected = "".join(f"[{i}] {t}\n\n" for i, t in enumerate(texts, 1))
    assert expected in prompt and data[q]["query"] in prompt


def test_gemma_thinking_tags_stripped():
    raw = '<|channel>thought\n<channel|>```json\n{"ranking": [2,1,3,4,5,6,7,8,9,10], "questionable_products": []}\n```'
    assert p2.parse_judgement(raw) == ([2, 1, 3, 4, 5, 6, 7, 8, 9, 10], [])
