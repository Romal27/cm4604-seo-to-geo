"""Systematic literature search for the CW1 report (Task 2).

Runs the same pre-registered Boolean queries on three open scholarly indexes
(OpenAlex, arXiv, DBLP) and saves every raw record plus a count summary, so the
search can be re-run and audited. Standard library only.

Usage: python review/search/run_search.py OUTDIR
"""
import json, sys, time, traceback, urllib.error, urllib.parse, urllib.request, xml.etree.ElementTree as ET
from datetime import datetime, timezone

OUT = sys.argv[1] if len(sys.argv) > 1 else "review/search/raw"
DATE_FROM, DATE_TO = "2023-01-01", "2026-12-15"
UA = {"User-Agent": "cm4604-literature-search/1.0 (student coursework)"}

# Pre-registered search strings (one concept block each).
QUERIES = {
    "S1_geo_core": [
        "generative engine optimization", "generative engine optimisation",
        "generative search engine optimization", "answer engine optimization",
        "conversational search engine optimization"],
    "S2_llm_ranking_manipulation": {
        "a": ["large language model", "LLM", "generative search", "conversational search", "AI search"],
        "b": ["ranking manipulation", "product visibility", "preference manipulation",
              "adversarial search engine optimization", "content optimization"]},
}

def get(url, tries=4):
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            body = e.read()[:300].decode("utf-8", "replace")
            print("retry", i, url[:120], e, body, file=sys.stderr); time.sleep(5 * (i + 1))
        except Exception as e:  # noqa: BLE001
            print("retry", i, url[:120], e, file=sys.stderr); time.sleep(5 * (i + 1))
    raise RuntimeError(url)

def q(phr):
    return "(" + " OR ".join(f'"{p}"' for p in phr) + ")"

def boolean(spec):
    return q(spec) if isinstance(spec, list) else q(spec["a"]) + " AND " + q(spec["b"])

# ---------- OpenAlex: title + abstract search ----------
# Without an API key OpenAlex serves only the first page of a result set, so the
# date window is split in halves until every slice fits on one page (<= 200).
OA_SELECT = ("id,doi,title,publication_year,publication_date,type,primary_location,"
             "authorships,cited_by_count,abstract_inverted_index,ids,language")

def _oa(flt, per_page, select=None):
    params = {"filter": flt, "per-page": per_page}
    if select:
        params["select"] = select
    return json.loads(get("https://api.openalex.org/works?" + urllib.parse.urlencode(params)))

def openalex(spec):
    from datetime import date, timedelta
    base = f"title_and_abstract.search:{boolean(spec)}"
    recs, slices = [], []
    todo = [(date.fromisoformat(DATE_FROM), date.fromisoformat(DATE_TO))]
    while todo:
        a, b = todo.pop()
        flt = f"{base},from_publication_date:{a},to_publication_date:{b}"
        n = _oa(flt, 1)["meta"]["count"]
        if n > 200 and a < b:
            mid = a + (b - a) // 2
            todo += [(a, mid), (mid + timedelta(days=1), b)]
            continue
        slices.append([str(a), str(b), n])
        if n == 0:
            continue
        for w in _oa(flt, 200, OA_SELECT)["results"]:
            inv = w.pop("abstract_inverted_index") or {}
            pos = sorted((i, t) for t, ix in inv.items() for i in ix)
            w["abstract"] = " ".join(t for _, t in pos)
            w["venue"] = ((w.pop("primary_location") or {}).get("source") or {}).get("display_name")
            w["authors"] = [a_["author"]["display_name"] for a_ in w.pop("authorships") or []]
            recs.append(w)
        time.sleep(1)
    total = _oa(f"{base},from_publication_date:{DATE_FROM},to_publication_date:{DATE_TO}", 1)["meta"]["count"]
    print("openalex total", total, "retrieved", len(recs), "slices", slices)
    return base + f" | {DATE_FROM}..{DATE_TO} | total={total}", recs

# ---------- arXiv: title OR abstract, submission date window ----------
def arxiv(spec):
    def blk(phr):
        return "(" + " OR ".join(f'ti:"{p}" OR abs:"{p}"' for p in phr) + ")"
    sq = blk(spec) if isinstance(spec, list) else blk(spec["a"]) + " AND " + blk(spec["b"])
    sq += f" AND submittedDate:[{DATE_FROM.replace('-', '')}0000 TO {DATE_TO.replace('-', '')}2359]"
    ns = {"a": "http://www.w3.org/2005/Atom"}
    recs, start = [], 0
    while True:
        url = "https://export.arxiv.org/api/query?" + urllib.parse.urlencode(
            {"search_query": sq, "start": start, "max_results": 200})
        root = ET.fromstring(get(url))
        total = int(root.find("{http://a9.com/-/spec/opensearch/1.1/}totalResults").text)
        ents = root.findall("a:entry", ns)
        for e in ents:
            recs.append({"id": e.find("a:id", ns).text, "title": " ".join(e.find("a:title", ns).text.split()),
                         "published": e.find("a:published", ns).text,
                         "authors": [a.find("a:name", ns).text for a in e.findall("a:author", ns)],
                         "abstract": " ".join(e.find("a:summary", ns).text.split())})
        start += len(ents)
        if not ents or start >= total:
            break
        time.sleep(3.5)
    return sq, recs

# ---------- DBLP: title-only index (phrases searched one at a time) ----------
def dblp(spec):
    phrases = spec if isinstance(spec, list) else None
    if phrases is None:
        return None, []
    recs = {}
    for p in phrases:
        url = "https://dblp.org/search/publ/api?" + urllib.parse.urlencode({"q": p, "format": "json", "h": 1000})
        raw = get(url)
        try:
            d = json.loads(raw)
        except ValueError:
            print("dblp non-JSON reply for", p, raw[:200], file=sys.stderr); time.sleep(10)
            d = json.loads(get(url))
        for h in (d["result"]["hits"].get("hit") or []):
            i = h["info"]; yr = int(i.get("year", 0))
            if 2023 <= yr <= 2026 and p.lower() in i.get("title", "").lower():
                recs[h["@id"]] = {"id": h["@id"], "title": i.get("title"), "year": yr,
                                  "venue": i.get("venue"), "doi": i.get("doi"), "phrase": p}
        time.sleep(2)
    return phrases, list(recs.values())

if __name__ == "__main__":
    import os
    os.makedirs(OUT, exist_ok=True)
    summary = {"run_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "window": [DATE_FROM, DATE_TO], "counts": {}}
    for name, spec in QUERIES.items():
        for src, fn in (("openalex", openalex), ("arxiv", arxiv), ("dblp", dblp)):
            try:
                qs, recs = fn(spec)
            except Exception as e:  # noqa: BLE001
                traceback.print_exc()
                summary["counts"][f"{name}/{src}"] = {"error": str(e)}; continue
            if qs is None:
                continue
            json.dump({"query": qs, "n": len(recs), "records": recs},
                      open(f"{OUT}/{name}__{src}.json", "w"), indent=1, ensure_ascii=False)
            summary["counts"][f"{name}/{src}"] = {"query": qs, "n": len(recs)}
            print(name, src, len(recs))
    json.dump(summary, open(f"{OUT}/summary.json", "w"), indent=1)
    # Echo a compact copy of every record into the job log so the search can be
    # audited from the run log alone (one JSON object per line).
    print("=====SUMMARY=====")
    print(json.dumps(summary))
    print("=====RECORDS=====")
    for f in sorted(os.listdir(OUT)):
        if "__" not in f:
            continue
        for r in json.load(open(f"{OUT}/{f}"))["records"]:
            print(json.dumps({"file": f, "id": r.get("id"), "doi": r.get("doi"),
                              "title": r.get("title"), "year": r.get("publication_year") or r.get("year") or (r.get("published") or "")[:4],
                              "type": r.get("type"), "language": r.get("language"), "venue": r.get("venue"),
                              "abstract": (r.get("abstract") or "")[:700]}, ensure_ascii=False))
    print("=====END=====")
