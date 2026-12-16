# Group 21: from SEO to GEO, simulated in two programs

CM4604 Research Trends, coursework 1, task 5.

- **Program 1 (historic):** a classic search engine built from BM25 (1972 to 1994) and PageRank (1998), each checked against trusted libraries.
- **Program 2 (recent):** the E-GEO generative shopping engine (2026), run with free open-weight models. *(not built yet)*

## Program 1 so far

| Step | Script | What it does |
| --- | --- | --- |
| 1 | `scripts/p1_step1_ranking_ladder.py` | Ranks BEIR SciFact five ways (word matching, Sparck Jones IDF, TF-IDF, own BM25, library BM25) and checks own BM25 against rank_bm25 and bm25s |
| 1b | `scripts/p1_step1b_significance.py` | Paired significance tests between the ladder rungs |
| 2 | `scripts/p1_step2_pagerank_check.py` | Own PageRank against NetworkX on the SNAP web-Google graph |
| tests | `tests/test_program1.py` | Hand-worked examples, including checkpoint 2's Table 1 and Figure 1 |

## How to run (free, laptop only)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# data: BeIR/scifact + BeIR/scifact-qrels from Hugging Face into data/,
#       web-Google.txt.gz from https://snap.stanford.edu/data/web-Google.html into data/
python -m pytest -q tests
python scripts/p1_step1_ranking_ladder.py
python scripts/p1_step1b_significance.py
python scripts/p1_step2_pagerank_check.py
```

The Lucene/Anserini check needs Java 21 and `anserini-2.4.0-fatjar.jar` from Maven Central (SHA-1 `41d4e0def3751c0163327c1d0b38a5778f260e55`); the exact commands are in `scripts/p1_anserini.sh`.
