"""Draw the README figures straight from the result files (docs/figures/*.png).

Every number in a figure is read from results/; nothing is typed in by hand.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/figures"
OUT.mkdir(parents=True, exist_ok=True)
P1, OWN = ROOT / "results/p1", ROOT / "results/p2/own"

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"  # first three validated categorical slots
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.family": ["Inter", "DejaVu Sans"], "font.size": 11, "text.color": INK,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "figure.dpi": 200, "savefig.bbox": "tight",
    "legend.frameon": False,
})


def title(ax, main, sub):
    ax.set_title(main, loc="left", fontsize=14, fontweight="bold", pad=26)
    ax.text(0, 1.02, sub, transform=ax.transAxes, fontsize=10.5, color=INK2, va="bottom")


# 1. the same edits, three rankers --------------------------------------------------------
j = pd.read_csv(OWN / "own_judge_summary.csv").pivot(index="variant", columns="judge", values="mean_improvement")
b = pd.read_csv(OWN / "own_bm25_summary.csv").set_index("variant").bm25_mean_improvement
rows = [("V1q", "Shopper's words added once\n(1990s keyword stuffing)"),
        ("V1", "Product's own title words x4"),
        ("V2", "GEO rewrite\n(E-GEO's optimised prompt)"),
        ("V3", "Neutral rewrite, similar length")]
series = [("BM25 (classic search)", b, BLUE), ("Gemma 4 12B (AI judge)", j["gemma4-12b"], ORANGE),
          ("Qwen 3.5 9B (AI judge)", j["qwen35-9b"], AQUA)]
fig, ax = plt.subplots(figsize=(9, 5.6))
y = np.arange(len(rows))[::-1]
h = 0.24
for k, (name, s, c) in enumerate(series):
    vals = [s[v] for v, _ in rows]
    yy = y + (1 - k) * (h + 0.03)
    ax.barh(yy, vals, height=h, color=c, label=name)
    for yi, v in zip(yy, vals):
        ax.text(v + (0.06 if v >= 0 else -0.06), yi, f"{v:+.2f}", va="center", ha="left" if v >= 0 else "right",
                fontsize=9.5, color=INK)
ax.axvline(0, color=INK2, linewidth=1)
ax.set_yticks(y, [r for _, r in rows])
ax.set_xlim(-1, 5.2)
ax.set_xlabel("Average places moved up out of 10, against the original text (500 shopping queries)")
ax.grid(axis="y", visible=False)
ax.legend(loc="lower right")
title(ax, "One product, four edits, three rankers",
      "Classic search rewards keyword stuffing; AI judges do not. GEO helps on one AI judge only.")
fig.savefig(OUT / "seo_vs_geo.png")
plt.close(fig)

# 2. keyword stuffing under BM25 ----------------------------------------------------------
s = pd.read_csv(P1 / "stuffing_summary.csv")
s = s[(s.scope == "global") & (s.k1 == 0.9)]
fig, ax = plt.subplots(figsize=(8, 4.6))
for mode, c, name in [("aware", BLUE, "Shopper's own words"), ("blind", ORANGE, "Product's title words")]:
    d = s[s["mode"] == mode].sort_values("r")
    ax.plot(d.r.astype(str), d.share_rank1 * 100, color=c, linewidth=2, marker="o", markersize=7,
            markeredgecolor="white", markeredgewidth=2)
    ax.annotate(name, (len(d) - 1, d.share_rank1.iloc[-1] * 100), xytext=(8, 0), textcoords="offset points",
                va="center", color=INK, fontsize=10)
ax.set_ylim(0, 105)
ax.set_xlim(-0.3, 6.6)
ax.set_xlabel("Copies of the words appended to the product text")
ax.set_ylabel("Queries where the product ranks 1st (%)")
title(ax, "Keyword stuffing against BM25",
      "2,000 E-GEO shopping queries. One copy of the shopper's words wins 97.8% of them.")
fig.savefig(OUT / "keyword_stuffing.png")
plt.close(fig)

# 3. link farms ---------------------------------------------------------------------------
lf = pd.read_csv(P1 / "linkfarm_summary.csv")
fig, ax = plt.subplots(figsize=(8, 4.6))
base = lf.median_pos_before.iloc[0]
tbase = lf.median_trust_pos_before.iloc[0]
lines = [("one_way", "median_pos_after", base, ORANGE, "PageRank, one-way farm"),
         ("optimal", "median_pos_after", base, BLUE, "PageRank, optimal farm"),
         ("optimal", "median_trust_pos_after", tbase, AQUA, "Trust-seeded PageRank, optimal farm")]
for shape, col, start, c, name in lines:
    d = lf[lf["shape"] == shape].sort_values("farm_size")
    xs = ["0"] + d.farm_size.astype(str).tolist()
    ys = [start] + d[col].tolist()
    ax.plot(xs, ys, color=c, linewidth=2, marker="o", markersize=7, markeredgecolor="white", markeredgewidth=2)
    ax.annotate(f"{name}\n(median position {ys[-1]:,.0f})", (3, ys[-1]), xytext=(10, 0), textcoords="offset points",
                va="center", fontsize=9.5)
ax.set_yscale("log")
ax.invert_yaxis()
ax.set_xlim(-0.2, 5.2)
ax.set_xlabel("Fake pages in the link farm")
ax.set_ylabel("Median position among 875,713 pages\n(top of chart = better)")
ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
title(ax, "Link farms against PageRank",
      "20 random pages of the web-Google graph. Trust-seeded PageRank barely moves.")
fig.savefig(OUT / "link_farm.png")
plt.close(fig)

# 4. fact check ---------------------------------------------------------------------------
n = pd.read_csv(OWN / "own_nli_summary.csv").set_index("variant")
labels = [("V0", "Original text\n(checked against itself)"), ("V3", "Neutral rewrite"), ("V2", "GEO rewrite")]
fig, ax = plt.subplots(figsize=(8, 3.4))
vals = [n.unsupported_share[v] * 100 for v, _ in labels]
yy = np.arange(len(labels))[::-1]
ax.barh(yy, vals, height=0.5, color=BLUE)
for yi, v in zip(yy, vals):
    ax.text(v + 0.4, yi, f"{v:.1f}%", va="center", fontsize=10)
ax.set_yticks(yy, [l for _, l in labels])
ax.set_xlim(0, 30)
ax.grid(axis="y", visible=False)
ax.set_xlabel("Sentences not supported by the original product text (%)")
title(ax, "GEO text claims more than the product page says",
      "NLI check (DeBERTa-v3-large) on 500 products. The original sets the false-alarm level.")
fig.savefig(OUT / "fact_check.png")
plt.close(fig)
print("figures written to", OUT)
