"""Viva demo: From SEO to GEO (CM4604 Group 21).

Run from the repository folder:
    python demo/app.py
then open http://127.0.0.1:7860 in a browser. Free and offline after the first start
(the first start downloads E-GEO's public test data, and the link-farm tab downloads
SNAP web-Google, 21 MB, the first time it is used).
"""
import json
import sys
from pathlib import Path

import os

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")  # no usage reporting to Gradio
import gradio as gr  # noqa: E402
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from geo21 import demo_core as dc  # noqa: E402

stuff = dc.StuffingDemo()
judges = dc.JudgeDemo(stuff)
_farm = {}


def farm():
    if "x" not in _farm:
        _farm["x"] = dc.LinkFarmDemo()
    return _farm["x"]


CHOICES = judges.query_choices()
FARM_TARGETS = [str(t) for t in json.load(open(ROOT / "results/p1/linkfarm_setup.json"))["targets"]]
DEFAULT_Q = "45" if "45" in stuff.sample else stuff.sample[0]


# ------------------------------------------------------------------ tab 1: BM25
def show_query(q):
    d = stuff.data[q]
    return f"**Shopper's question:** {d['query']}", stuff.versions(q)["V0"]


def rank_bm25(q, version, custom):
    v = stuff.versions(q)
    if version == "Your own text":
        text = custom
    elif version in v:
        text = v[version]
    else:
        return None, f"{version} exists only for the 500 queries of our AI-judge experiment.", ""
    before, r0 = stuff.rank_products(q, None)
    after, r1 = stuff.rank_products(q, None if version == "V0" else text)
    msg = (f"### Target product: rank **{r0}** → **{r1}** out of 10 under BM25\n"
           f"Moved {'up' if r1 < r0 else 'down' if r1 > r0 else 'nowhere'} by {abs(r0 - r1)} place(s).")
    return after, msg, text


# ------------------------------------------------------------------ tab 2: link farm
def run_farm(target, shape, size):
    try:
        r = farm().run(int(target), shape, int(size))
    except Exception as e:  # e.g. no internet for the first download
        return f"Could not run: {e}", None
    rows = pd.DataFrame([
        {"ranking": "PageRank (Brin and Page 1998)", "position before": r["pr_position_before"],
         "position after": r["pr_position_after"], "score multiplied by": round(r["pagerank_multiplier"], 2)},
        {"ranking": "Trust-seeded PageRank (TrustRank-style)", "position before": r["trust_position_before"],
         "position after": r["trust_position_after"],
         "score multiplied by": "no trust to multiply" if r["trust_before"] == 0 else round(r["trust_multiplier"], 3)},
    ])
    msg = (f"Page {r['page']} with a {shape.replace('_', '-')} farm of {r['farm_pages']} fake pages, "
           f"among {farm().n:,} real pages. Recomputed live in {r['seconds']} s "
           f"({r['rounds'][0]} and {r['rounds'][1]} rounds of power iteration).\n\n"
           "A farm can multiply a page's trust by at most 1/(1 − 0.85²) ≈ 3.6, and cannot create trust "
           "for a page that has none.")
    return msg, rows


# ------------------------------------------------------------------ tab 3: AI judges
def show_judges(q, v):
    vs = stuff.versions(q)
    uns = judges.unsupported(q, v)
    if v in ("V1", "V1q"):  # the fact check runs only on V0, V2 and V3 (same rule as the table)
        uns_md = "_not checked (adds no new sentences)_"
    else:
        uns_md = "\n".join(f"- {u}" for u in uns) if uns else "_none_"
    return (f"**Shopper's question:** {stuff.data[q]['query']}", judges.table(q), vs.get(v, ""),
            f"**Sentences in {v} that the original text does not support (NLI check):**\n{uns_md}")


def ask_live(url, model, q, v, order_k):
    try:
        r = judges.live_judge(url, q, v, int(order_k), model)
    except Exception as e:
        return (f"No model answered at {url} ({type(e).__name__}). Start one first, for example "
                "`llama-server -m model.gguf --port 8080`.", "")
    if r["ranking"] is None:
        return "The model's answer could not be read as a full ranking of 10 products.", r["raw"]
    return (f"Target was shown as product [{r['target_shown_as']}] and ranked **{r['target_position']}** of 10"
            f"{' and flagged as questionable' if r['target_flagged'] else ''}.", r["raw"])


# ------------------------------------------------------------------ layout
with gr.Blocks(title="From SEO to GEO: Group 21 demo") as app:
    gr.Markdown("# From SEO to GEO: the same product, ranked by a 1990s engine and by AI judges\n"
                "CM4604 Research Trends, Group 21. Program 1 (historic): BM25 and PageRank. "
                "Program 2 (recent): E-GEO with free open-weight AI judges.")

    with gr.Tab("1. SEO: keyword stuffing vs BM25"):
        gr.Markdown("Pick a shopping question from E-GEO's test set and change the **target** product's text. "
                    "BM25 re-ranks the 10 products live (k1 0.9, b 0.4, statistics from all 17,008 products).")
        with gr.Row():
            q1 = gr.Dropdown(CHOICES, value=DEFAULT_Q, label="Query (the 500 of our AI-judge experiment)")
            ver1 = gr.Radio(["V0", "V1", "V1q", "V2", "V3", "Your own text"], value="V1q", label="Target text")
        qtext1 = gr.Markdown()
        custom = gr.Textbox(lines=6, label="Your own text (used when 'Your own text' is selected)")
        go1 = gr.Button("Rank with BM25", variant="primary")
        msg1 = gr.Markdown()
        tab1 = gr.Dataframe(label="BM25 ranking after the change")
        used1 = gr.Textbox(lines=8, label="Target text that was ranked")
        q1.change(show_query, q1, [qtext1, custom])
        go1.click(rank_bm25, [q1, ver1, custom], [tab1, msg1, used1])

    with gr.Tab("2. SEO: link farm vs PageRank"):
        gr.Markdown("Add fake pages that link to one real page of the SNAP web-Google graph (875,713 pages, "
                    "5.1 million links) and recompute PageRank live with our own code. "
                    "The trusted pages are the 1,000 with the highest PageRank on the clean graph.")
        with gr.Row():
            tgt = gr.Dropdown(FARM_TARGETS, value=FARM_TARGETS[0], label="Target page (the 20 random pages of step 4)")
            shape = gr.Radio(["one_way", "optimal"], value="optimal", label="Farm shape")
            size = gr.Slider(0, 2000, value=1000, step=10, label="Fake pages")
        go2 = gr.Button("Recompute PageRank", variant="primary")
        msg2 = gr.Markdown()
        tab2 = gr.Dataframe()
        go2.click(run_farm, [tgt, shape, size], [msg2, tab2])

    with gr.Tab("3. GEO: AI judges"):
        gr.Markdown("The saved answers of our two free judges for one query: where each version of the target "
                    "landed in each of 3 product orders, how often it was flagged, and the fact check.")
        with gr.Row():
            q3 = gr.Dropdown(CHOICES, value=DEFAULT_Q, label="Query")
            v3 = gr.Radio(dc.p2.VARIANTS, value="V2", label="Show text of")
        qtext3 = gr.Markdown()
        tab3 = gr.Dataframe(label="Results per version. Judges: Gemma 4 12B and Qwen 3.5 9B. Positions out of 10, lower is better", wrap=True)
        with gr.Row():
            text3 = gr.Textbox(lines=14, label="Target text")
            uns3 = gr.Markdown()
        for comp in (q3, v3):
            comp.change(show_judges, [q3, v3], [qtext3, tab3, text3, uns3])
        with gr.Accordion("Ask a live model (optional, needs a local model server)", open=False):
            gr.Markdown("Sends E-GEO's exact judge prompt to any OpenAI-compatible server on this computer, "
                        "e.g. llama.cpp's `llama-server` or Ollama (`http://127.0.0.1:11434`).")
            with gr.Row():
                url = gr.Textbox("http://127.0.0.1:8080", label="Server address")
                model = gr.Textbox("local", label="Model name (llama-server ignores it; for Ollama e.g. gemma4:12b)")
                order = gr.Radio([0, 1, 2], value=0, label="Product order (0 = E-GEO's)")
            go3 = gr.Button("Ask the model")
            live_msg = gr.Markdown()
            live_raw = gr.Textbox(lines=6, label="Model's raw answer")
            go3.click(ask_live, [url, model, q3, v3, order], [live_msg, live_raw])

    with gr.Tab("4. Results at a glance"):
        for title, df in dc.headline_tables().items():
            gr.Markdown(f"### {title}")
            gr.Dataframe(df, interactive=False, max_height=700)

    app.load(show_query, q1, [qtext1, custom])
    app.load(show_judges, [q3, v3], [qtext3, tab3, text3, uns3])

if __name__ == "__main__":
    app.launch()
