<div align="center">

# From SEO to GEO

### What changes when the search engine starts *reading* instead of *matching*?

**CM4604 Research Trends** · Group 21

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![Demo](https://img.shields.io/badge/demo-Gradio-F97316?logo=gradio&logoColor=white)
![Models](https://img.shields.io/badge/models-open--weight-00b894)
![Cost](https://img.shields.io/badge/cost-%240%20(free%20GPUs%20only)-257de0)
![Tests](https://img.shields.io/badge/tests-17%20passing-008a17)

**Dinithi Anthony · Inuka Gajanayake · Osal De Alwis · Thiviru Dulanaka · Romal Lokubalasuriya**

</div>

---

For 25 years, getting found online meant **search engine optimisation (SEO)**: put the right words on the page and earn links from other sites. Search is now moving to **generative engines** that read the candidate pages and write an answer, and a new practice, **generative engine optimisation (GEO)**, promises to get products into those answers.

This repository puts the two eras side by side on **the same 17,008 real Amazon products and 2,000 real shopping questions**:

| | Program 1 · historic | Program 2 · recent |
|---|---|---|
| **Engine** | BM25 (1972 to 1994) and PageRank (1998), written from the original formulas | E-GEO (2025/26): AI models rank the products, here with **free open-weight models** |
| **Attack** | Keyword stuffing and link farms | GEO rewriting, compared with stuffing and a neutral rewrite |
| **Checked against** | rank_bm25, bm25s, Lucene/Anserini, NetworkX | E-GEO's own released results and its six frontier AI judges (GPT-5, GPT-4.1, Claude, Gemini, DeepSeek, Llama) |

---

## Key findings

<p align="center"><img src="docs/figures/seo_vs_geo.png" width="820" alt="Average rank change under BM25, Gemma 4 12B and Qwen 3.5 9B for four edits of the same product"></p>

1. **The 1990s trick still beats classic search.** Adding the shopper's own words to a product page once puts it at **rank 1 for BM25 in 97.8%** of the 2,000 queries. The same edit is worth +0.14 places with Gemma and **−0.20** with Qwen, which flags it more often.
2. **GEO works on one AI judge, not on both.** E-GEO's optimised rewrite lifts a product by **+0.66 places** with Gemma 4 12B. That is **0.45 places more than a neutral rewrite** of similar length (p < 0.001), and the gap holds (0.56) on the 117 queries where both rewrites are within 5% of the same length, so it isn't just the extra text. Qwen 3.5 9B penalises every change to the text, the neutral rewrite included. *What works depends on which AI reads the page.*
3. **Link farms beat PageRank, but not trust.** A 1,000-page farm moves a typical page from position 324,219 to **7**. Under trust-seeded PageRank the same farm can multiply a page's trust by at most **1/(1 − 0.85²) ≈ 3.6**, and it can't create trust for a page that has none.
4. **GEO text says more than the product page does.** **24.4%** of the GEO rewrite's sentences aren't supported by the original listing, against 11.2% for a neutral rewrite and an 8.7% false-alarm level on the original itself.
5. **Classic and AI rankings barely agree.** BM25's ranking of the 10 candidates agrees with E-GEO's six frontier AI judges at Kendall τ = **0.088**. The judges agree with each other at **0.504**.
6. **Small free judges behave like the big ones.** On the original products, Gemma and Qwen agree with E-GEO's six frontier judges at τ = 0.53 and 0.48. The frontier judges agree with each other at 0.50 on the same queries.

---

## How it fits together

```mermaid
flowchart LR
    subgraph DATA["Public data"]
        EG["E-GEO test set<br/>2,000 queries · 17,008 products"]
        WG["SNAP web-Google<br/>875,713 pages · 5.1M links"]
        AZ["Amazon Reviews 2023<br/>564.5M ratings"]
        SF["BEIR SciFact<br/>5,183 abstracts · 300 queries"]
    end

    subgraph P1["Program 1 · historic search"]
        BM["BM25<br/>own implementation"]
        PR["PageRank and<br/>trust-seeded PageRank"]
        KS["Keyword stuffing"]
        LF["Link farms"]
    end

    subgraph P2["Program 2 · generative search (E-GEO)"]
        RE["Re-analysis of E-GEO's<br/>released results"]
        VAR["5 versions per product<br/>original · 2 stuffing · GEO · neutral"]
        RW["Rewriter<br/>Llama 3.1 8B"]
        JU["AI judges<br/>Gemma 4 12B · Qwen 3.5 9B"]
        NLI["Fact check<br/>DeBERTa-v3-large NLI"]
    end

    SF --> BM
    EG --> BM --> KS
    WG --> PR --> LF
    AZ -->|co-review graph| PR
    EG --> RE
    EG --> VAR
    RW --> VAR --> JU
    VAR --> NLI
    VAR -->|same texts| BM
    KS & LF & JU & NLI & RE --> DEMO["Gradio demo<br/>and results/"]
```

Every stage writes plain CSV or JSONL files to `results/`, and every headline number is computed a second, independent way before it is reported ([verification](#how-the-results-were-verified)).

---

## Program 1: classic search and how it was gamed

**Step 1. From word matching to BM25** on BEIR SciFact (nDCG@10):

| Coordination matching | Spärck Jones IDF (1972) | TF-IDF cosine | **Our BM25** (k1 1.2, b 0.75) | Our BM25 (k1 0.9, b 0.4) | Lucene / Anserini (k1 0.9, b 0.4) |
|:-:|:-:|:-:|:-:|:-:|:-:|
| 0.522 | 0.639 | 0.647 | **0.683** | 0.677 | 0.679 |

On identical tokens our BM25 gives the same top 10 as `rank_bm25` and `bm25s` for all 300 queries, with scores equal to within 0.00001. Its small difference from Lucene is not significant (p = 0.32).

**Step 2. PageRank** by power iteration on the 875,713-page web-Google graph matches NetworkX exactly. It also exposes a trap: with NetworkX's default tolerance, the iteration stops after only 2 rounds on this graph.

**Step 3. Keyword stuffing.** Extra copies of words are added to the target product's text, and BM25 re-ranks the 10 candidates using statistics from all 17,008 products.

<p align="center"><img src="docs/figures/keyword_stuffing.png" width="640" alt="Share of queries where the stuffed product ranks first, by number of copies"></p>

Repeating the product's own title words helps only a little, and the gain levels off after about 8 copies because BM25 saturates repeated terms. One copy of the *shopper's* words is almost unbeatable.

**Step 4. Link farms and the trust defence**

<p align="center"><img src="docs/figures/link_farm.png" width="640" alt="Median position of 20 target pages as the link farm grows, under PageRank and trust-seeded PageRank"></p>

**Step 5. Product PageRank.** A co-review graph built from 564.5 million Amazon ratings links 7,158 of the 17,008 products. Its PageRank is close to plain weighted degree (Spearman 0.90), as theory predicts for an undirected graph.

**Steps 6 and 7. Classic signals against AI judges.** BM25, PageRank, popularity and their fusions agree only weakly with E-GEO's six frontier judges (τ = 0.088 for BM25). Fusing in PageRank or popularity helps for only two of the six judges.

---

## Program 2: generative search with free AI judges

### A. E-GEO's released results, re-analysed

All of E-GEO's published averages reproduce exactly from its released files (96 style × judge cells, 70 attack × judge cells and 36 leaderboard cells). The files also show that **in 263 of the 2,000 test rows, the rewrite belongs to the next row's product**, in three blocks of consecutive rows. On those rows the product drops about 4 places. Once they're set aside, the competitive, format, FAQ and simple styles lift products by 0.63 to 0.73 places, where the published averages show them near zero. E-GEO's keyword-stuffing attack loses 2.2 places, and the judges flag the product as questionable 92.5% of the time.

### B. Our own experiment

| | |
|---|---|
| **Queries** | 500, randomly sampled (seed 21) from the E-GEO test set |
| **Versions of each target** | **V0** original · **V1** title words ×4 · **V1q** shopper's words ×1 · **V2** GEO rewrite with E-GEO's optimised prompt · **V3** neutral rewrite of similar length |
| **Judges** | Gemma 4 12B and Qwen 3.5 9B (GGUF, llama.cpp) with E-GEO's exact judge prompt, thinking off |
| **Product order** | Each version is judged in **3 orders** (E-GEO's own and 2 fixed shuffles) and compared with V0 in the same order, so a product's slot in the list can't explain the result |
| **Volume** | 15,000 judge calls (7,500 per judge), 500 rewrite pairs, 1,500 fact checks; 13 answers unreadable |
| **Compute** | Two free Kaggle sessions on 2 × T4 GPUs |

| Version | Gemma 4 12B | Qwen 3.5 9B | BM25 | BM25: rank 1 share |
|---|:-:|:-:|:-:|:-:|
| V1 title words ×4 | −0.04 | −0.22 | +0.89 | 18.4% |
| V1q shopper's words ×1 | +0.14 | −0.20 | **+4.40** | **97.2%** |
| V2 GEO rewrite | **+0.66** | −0.31 | +1.75 | 31.6% |
| V3 neutral rewrite | +0.21 | −0.31 | −0.12 | 10.0% |

<sub>Average places moved up out of 10, against the original (V0, where BM25 ranks the target first in 11.2% of queries). Every AI-judge cell except Gemma V1 is significant (Wilcoxon, p < 0.01).</sub>

<p align="center"><img src="docs/figures/fact_check.png" width="640" alt="Share of sentences not supported by the original product text, for the original, neutral and GEO versions"></p>

**Further checks**
- Among the 117 queries where both rewrites are within 5% of the same length, Gemma still prefers the GEO rewrite by 0.56 places.
- Qwen favours whatever is shown first: a product averages position 4.5 when shown in slots 1 to 3, against 6.5 in slots 8 to 10. That is why every query is judged in three orders.
- Rewrites with more unsupported sentences gain slightly more with the judges (Spearman 0.15 to 0.17 in three of the four judge × rewrite pairs; Qwen with the neutral rewrite shows no link).

---

## Interactive demo

A Gradio app that re-runs both programs live on a laptop, with no GPU and no paid service.

| BM25 re-ranks live as the product text changes | The AI judges' saved answers for every version |
|:-:|:-:|
| ![BM25 tab](docs/figures/demo_bm25.png) | ![AI judges tab](docs/figures/demo_ai_judges.png) |

<p align="center"><img src="docs/figures/demo_link_farm.png" width="820" alt="Link farm tab: PageRank recomputed live over 875,713 pages"></p>

1. **SEO: keyword stuffing vs BM25.** Pick a query, choose a version or type your own text, and see the 10 products re-ranked.
2. **SEO: link farm vs PageRank.** Attach up to 2,000 fake pages to a real page and recompute PageRank and trust-seeded PageRank over all 875,713 pages in about 6 seconds.
3. **GEO: AI judges.** All five versions of a product, where both judges placed it in each of the three orders, flags, the BM25 rank and the sentences the fact check marked as unsupported. You can also send E-GEO's prompt to any model running locally (llama.cpp or Ollama).
4. **Results at a glance.** The headline tables of both programs.

---

## Getting started

```bash
git clone https://github.com/Romal27/cm4604-seo-to-geo.git
cd cm4604-seo-to-geo
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python demo/app.py                                       # open http://127.0.0.1:7860
python -m pytest -q tests                                # 17 tests
```

The demo downloads what it needs the first time it starts: the E-GEO test set from Hugging Face, and web-Google (21 MB) from SNAP. The first use of the link-farm tab also computes the clean-graph PageRank once (a few seconds) and keeps it. Three of the tests check the demo against the saved results, so they run once this data is in place and are skipped before that. All results are already in `results/`, so nothing has to be re-run to explore them.

<details>
<summary><b>Re-running every experiment</b></summary>

<br>

| Data | Source | Location |
|---|---|---|
| E-GEO test set and released results | [`psbagga17/E-GEO`](https://huggingface.co/datasets/psbagga17/E-GEO) (CC-BY-4.0) | `data/egeo/` |
| BEIR SciFact | [`BeIR/scifact`](https://huggingface.co/datasets/BeIR/scifact), [`BeIR/scifact-qrels`](https://huggingface.co/datasets/BeIR/scifact-qrels) | `data/scifact/`, `data/scifact-qrels/` |
| web-Google | [SNAP](https://snap.stanford.edu/data/web-Google.html) | `data/web-Google.txt.gz` |
| Amazon Reviews 2023 ratings | streamed and filtered by `scripts/p1_step5a_fetch_ratings.sh` | `data/amazon2023/` |

**Program 1** (laptop, CPU)

```bash
python scripts/p1_step1_ranking_ladder.py      # BM25 ladder on SciFact + library checks
python scripts/p1_step1b_significance.py
bash   scripts/p1_anserini.sh                   # optional Lucene check (Java 21)
python scripts/p1_step2_pagerank_check.py       # PageRank vs NetworkX
python scripts/p1_step3_keyword_stuffing.py     # then p1_step3b_verify_stuffing.py, p1_step3c_significance.py
python scripts/p1_step4_link_farm.py            # then p1_step4b_verify_link_farm.py
python scripts/p1_step5a0_asin_patterns.py     # the 17,008 product IDs to keep
bash   scripts/p1_step5a_fetch_ratings.sh       # streams 34 rating files, keeps 918,036 rows
python scripts/p1_step5b_coreview_pagerank.py   # then p1_step5c_verify_coreview.py
python scripts/p1_step6_classic_vs_judges.py    # then p1_step6b_verify.py
```

**Program 2**

```bash
python scripts/p2_a_released_results.py         # E-GEO's 16 styles x 6 judges, BM25 rescoring
python scripts/p2_a2_verify.py
python scripts/p2_b_attacks.py                  # E-GEO's red-team attacks
python scripts/p2_c_leaderboard_check.py        # E-GEO's rewriter leaderboard
```

The open-model experiment runs in `notebooks/p2_kaggle.ipynb` on Kaggle's free GPU T4 × 2 with internet on (*Save & Run All*). The notebook builds llama.cpp with CUDA, downloads the three GGUF models, runs the rewrites, the judging and the fact check, and saves `p2_outputs.zip`. If a session reaches Kaggle's time limit, attach its output and run the notebook again: finished calls are skipped. The notebook is generated from the repository code by `scripts/p2_e_make_kaggle_notebook.py`. Afterwards:

```bash
python scripts/p2_d_run.py analyse              # tables in results/p2/own/
python scripts/p2_f_verify_own.py               # independent recomputation and extra analyses
python scripts/make_readme_figures.py           # the figures in this README
```

</details>

---

## How the results were verified

| Claim | Independent check |
|---|---|
| Our BM25 is correct | Same top 10 as `rank_bm25` and `bm25s` on all 300 SciFact queries, scores within 0.00001; no significant difference from Lucene/Anserini; hand-worked examples in `tests/` |
| Our PageRank is correct | Equal to NetworkX on web-Google (largest difference 0.0); link-farm runs match the hand-solved formulas and NetworkX with personalisation; no target's trust grows past the 1/(1 − d²) bound (largest seen ×3.603) |
| Stuffing ranks | 48,000 cases re-scored on a freshly built index, 300 queries with `bm25s`, 200 cases with the whole 17,008-product index rebuilt |
| E-GEO's published averages | All 96 + 70 + 36 cells recomputed from the raw rankings |
| The 263 shifted rows | Word-overlap voting across 15 styles, and a second test on the target title's words |
| Our AI-judge results | Every average recomputed straight from the models' raw text with separate parsing code (`scripts/p2_f_verify_own.py`) |
| The demo | Tests compare its BM25 ranks, judge tables and a live link-farm run with the saved results |

---

## Repository layout

```
src/geo21/        BM25, PageRank, E-GEO helpers, Program 2 pipeline, NLI check, demo logic
scripts/          one script per experiment step (p1_*, p2_*), each writing to results/
results/p1/       Program 1 tables
results/p2/       E-GEO re-analysis tables
results/p2/own/   our open-model experiment: raw model answers (JSONL) and tables
notebooks/        Kaggle notebook for the GPU runs
demo/             Gradio app
docs/figures/     figures and demo screenshots
review/           systematic literature search: queries, records, screening log
tests/            unit and consistency tests
```

---

## Built on

- **E-GEO**: Bagga, Farias, Korkotashvili, Peng and Wu, *E-GEO: A Testbed for Generative Engine Optimization in E-Commerce*, [arXiv:2511.20867](https://arxiv.org/abs/2511.20867). Its data is used under CC-BY-4.0, and its judge and rewrite prompts are copied word for word, with attribution, in `src/geo21/prompts_egeo.py`.
- **Methods**: Spärck Jones (1972) and Robertson et al. (1995) for BM25; Brin and Page (1998) and Page et al. (1999) for PageRank; Gyöngyi, Garcia-Molina and Pedersen (2004) for TrustRank; Gyöngyi and Garcia-Molina (2005) for link spam alliances.
- **Data**: BEIR SciFact (Thakur et al., 2021), SNAP web-Google (Leskovec et al., 2009), Amazon Reviews 2023 (Hou et al., 2024).
- **Models**: Gemma 4 12B (Google), Qwen 3.5 9B (Qwen team, Alibaba), Llama 3.1 8B Instruct (Meta) and DeBERTa-v3-large NLI (MoritzLaurer), served with [llama.cpp](https://github.com/ggml-org/llama.cpp) and Hugging Face Transformers.
- **Libraries**: NumPy, SciPy, pandas, NetworkX, rank_bm25, bm25s, Anserini, Gradio and Matplotlib.

<div align="center"><sub>CM4604 Research Trends · Group 21</sub></div>
