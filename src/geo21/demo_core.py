"""Logic behind the viva demo (demo/app.py). Kept free of any user-interface code so it can be tested.

Everything here reuses the project's own code and saved results:
  SEO, keyword stuffing  -> BM25 from Program 1 on E-GEO's products, recomputed live
  SEO, link farm         -> our PageRank on SNAP web-Google, recomputed live (about 3 s per run)
  GEO, AI judges         -> the saved answers of Qwen 3.5 9B and Gemma 4 12B from Program 2,
                            plus an optional live call to any local OpenAI-compatible model server
"""
from __future__ import annotations

import gzip
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import p2
from .egeo import content_words, format_product, load_test, rank_of
from .pagerank import build_transition, pagerank

ROOT = Path(__file__).resolve().parents[2]
EGEO_DIR = ROOT / "data/egeo/data"
WEB_GOOGLE = ROOT / "data/web-Google.txt.gz"
WEB_GOOGLE_CACHE = ROOT / "data/web-Google.npz"
P1, P2, OWN = ROOT / "results/p1", ROOT / "results/p2", ROOT / "results/p2/own"
VERSION_NAMES = {
    "V0": "V0 original",
    "V1": "V1 title words x4 (query-blind stuffing)",
    "V1q": "V1q shopper's words x1 (query-aware stuffing)",
    "V2": "V2 GEO rewrite (E-GEO 'unique' prompt, Llama 3.1 8B)",
    "V3": "V3 neutral rewrite, similar length to V2",
}
JUDGES = {"gemma4-12b": "Gemma", "qwen35-9b": "Qwen"}  # Gemma 4 12B, Qwen 3.5 9B


# ------------------------------------------------------------------ data
def ensure_egeo_data() -> None:
    """Download E-GEO's public test set (CC-BY-4.0) from Hugging Face if it is missing."""
    need = ["test_data.json", "test_selected_products.json"]
    if all((EGEO_DIR / f).exists() for f in need):
        return
    from huggingface_hub import hf_hub_download
    EGEO_DIR.mkdir(parents=True, exist_ok=True)
    for f in need:
        path = hf_hub_download("psbagga17/E-GEO", f"data/{f}", repo_type="dataset")
        (EGEO_DIR / f).write_bytes(Path(path).read_bytes())


def ensure_web_google() -> None:
    """Download SNAP web-Google (Leskovec et al. 2009) if it is missing."""
    if WEB_GOOGLE.exists() or WEB_GOOGLE_CACHE.exists():
        return
    import requests
    WEB_GOOGLE.parent.mkdir(parents=True, exist_ok=True)
    r = requests.get("https://snap.stanford.edu/data/web-Google.txt.gz", timeout=600)
    r.raise_for_status()
    WEB_GOOGLE.write_bytes(r.content)


# ------------------------------------------------------------------ SEO 1: BM25
class StuffingDemo:
    def __init__(self):
        ensure_egeo_data()
        self.data, self.sel = load_test(EGEO_DIR)
        self.bm = p2.BM25Stats(self.data)
        self.rewrites = {r["qid"]: r for r in p2.load_jsonl(OWN / "rewrites.jsonl")}
        self.sample = json.load(open(OWN / "sample_qids.json")) if (OWN / "sample_qids.json").exists() else []

    def versions(self, q: str) -> dict[str, str]:
        v = p2.rule_variants(self.data, self.sel, q)
        if q in self.rewrites:
            v["V2"], v["V3"] = self.rewrites[q]["V2"], self.rewrites[q]["V3"]
        return v

    def target_index(self, q: str) -> int:
        return self.sel[q]["ind"]

    def rank_products(self, q: str, new_text: str | None):
        """Table of the 10 products ranked by BM25, with the target's text replaced by new_text."""
        ti = self.target_index(q)
        s = self.bm.scores(self.data, q, ti, new_text)
        qwords = set(content_words(self.data[q]["query"]))
        rows = []
        for i, p in enumerate(self.data[q]["products"]):
            text = new_text if (i == ti and new_text is not None) else format_product(p)
            rows.append({"rank": rank_of(s, i), "target": "TARGET" if i == ti else "",
                         "product": p.get("title", "")[:90], "bm25_score": round(float(s[i]), 3),
                         "shopper_words_in_text": len(qwords & set(content_words(text)))})
        return pd.DataFrame(rows).sort_values("rank").reset_index(drop=True), rank_of(s, ti)


# ------------------------------------------------------------------ SEO 2: link farm
class LinkFarmDemo:
    """Live link farm on web-Google, exactly as scripts/p1_step4_link_farm.py (d 0.85, tol 1e-12)."""
    D, TOL, N_SEEDS = 0.85, 1e-12, 1000

    def __init__(self):
        ensure_web_google()
        if WEB_GOOGLE_CACHE.exists():
            z = np.load(WEB_GOOGLE_CACHE)
            self.src, self.dst, self.ids = z["src"], z["dst"], z["ids"]
        else:
            with gzip.open(WEB_GOOGLE, "rt") as f:
                arr = np.loadtxt((line for line in f if not line.startswith("#")), dtype=np.int64)
            self.ids = np.unique(arr)
            self.src = np.searchsorted(self.ids, arr[:, 0])
            self.dst = np.searchsorted(self.ids, arr[:, 1])
            np.savez(WEB_GOOGLE_CACHE, src=self.src, dst=self.dst, ids=self.ids)
        self.n = len(self.ids)
        base_f, trust_f = P1 / "linkfarm_base_pr.npy", P1 / "linkfarm_base_trust.npy"
        if base_f.exists() and trust_f.exists():
            self.base, self.base_trust = np.load(base_f), np.load(trust_f)
            self.seeds = np.zeros(self.n, dtype=bool)
            self.seeds[np.argsort(-self.base, kind="stable")[:self.N_SEEDS]] = True
        else:
            # Fresh clone (the .npy files are not in git): compute the clean-graph runs as in
            # step 4 (about 5 s) and keep them for the next start.
            M, dangling = build_transition(self.src, self.dst, self.n)
            self.base, _, _ = pagerank(M, dangling, d=self.D, tol=self.TOL, max_iter=10000)
            self.seeds = np.zeros(self.n, dtype=bool)
            self.seeds[np.argsort(-self.base, kind="stable")[:self.N_SEEDS]] = True
            p = self.seeds.astype(float)
            self.base_trust, _, _ = pagerank(M, dangling, d=self.D, p=p, tol=self.TOL, max_iter=10000, x0=p)
            P1.mkdir(parents=True, exist_ok=True)
            np.save(base_f, self.base)
            np.save(trust_f, self.base_trust)
        self.targets = json.load(open(P1 / "linkfarm_setup.json"))["targets"]

    def _position(self, x, t):
        return int(np.sum(x[:self.n] > x[t]) + 1)

    def run(self, target_page: int, shape: str, m: int) -> dict:
        t = int(np.searchsorted(self.ids, target_page))
        assert self.ids[t] == target_page, "unknown page id"
        out = {"page": target_page, "shape": shape, "farm_pages": m,
               "pr_position_before": self._position(self.base, t),
               "trust_position_before": self._position(self.base_trust, t)}
        if m == 0:
            x, y, r1, r2, secs = self.base, self.base_trust, 0, 0, 0.0
        else:
            t0 = time.time()
            farm = np.arange(self.n, self.n + m)
            s, d = [self.src, farm], [self.dst, np.full(m, t)]
            if shape == "optimal":
                s.append(np.full(m, t))
                d.append(farm)
            s, d, n2 = np.concatenate(s), np.concatenate(d), self.n + m
            M, dangling = build_transition(s, d, n2)
            x, r1, _ = pagerank(M, dangling, d=self.D, tol=self.TOL, max_iter=10000)
            p = np.zeros(n2)
            p[:self.n][self.seeds] = 1.0
            y, r2, _ = pagerank(M, dangling, d=self.D, p=p, tol=self.TOL, max_iter=10000, x0=p)
            secs = time.time() - t0
        out.update({"pr_position_after": self._position(x, t),
                    "pagerank_multiplier": float(x[t] / self.base[t]),
                    "trust_position_after": self._position(y, t),
                    "trust_before": float(self.base_trust[t]), "trust_after": float(y[t]),
                    "trust_multiplier": float(y[t] / self.base_trust[t]) if self.base_trust[t] > 0 else float("nan"),
                    "rounds": (r1, r2), "seconds": round(secs, 1)})
        return out


# ------------------------------------------------------------------ GEO: AI judges
class JudgeDemo:
    def __init__(self, stuffing: StuffingDemo):
        self.s = stuffing
        self.calls = pd.read_csv(OWN / "own_judge_per_call.csv", dtype={"qid": str})
        self.bm25 = pd.read_csv(OWN / "own_bm25_per_query.csv", dtype={"qid": str})
        self.nli = {(r["qid"], r["variant"]): r for r in p2.load_jsonl(OWN / "nli.jsonl")}

    def query_choices(self) -> list[tuple[str, str]]:
        return [(f"{q}: {self.s.data[q]['query'][:80]}", q) for q in self.s.sample]

    def table(self, q: str) -> pd.DataFrame:
        rows = []
        for v in p2.VARIANTS:
            b = self.bm25[(self.bm25.qid == q) & (self.bm25.variant == v)]
            row = {"version": VERSION_NAMES[v], "words": int(b.words.iloc[0]) if len(b) else None,
                   "BM25 rank": int(b.bm25_rank.iloc[0]) if len(b) else None}
            for j, name in JUDGES.items():
                c = self.calls[(self.calls.judge == j) & (self.calls.qid == q) & (self.calls.variant == v)].sort_values("order_k")
                pos = [int(x) if pd.notna(x) else None for x in c.target_pos]
                ok = [x for x in pos if x is not None]
                row[f"{name}: 3 orders"] = ", ".join("-" if x is None else str(x) for x in pos)
                row[f"{name}: mean"] = round(float(np.mean(ok)), 2) if ok else None
                row[f"{name}: flagged"] = f"{int((c.target_flagged == True).sum())}/{len(c)}"  # noqa: E712
            n = self.nli.get((q, v))
            row["unsupported sentences"] = (f"{n['n_unsupported']}/{n['n_sentences']}" if n
                                            else "not checked (adds no new sentences)")
            rows.append(row)
        return pd.DataFrame(rows)

    def unsupported(self, q: str, v: str) -> list[str]:
        n = self.nli.get((q, v))
        return n["unsupported"] if n else []

    def live_judge(self, url: str, q: str, v: str, order_k: int, model: str = "local") -> dict:
        """Ask a running OpenAI-compatible server (llama.cpp's llama-server, Ollama, ...) with E-GEO's prompt."""
        data, ti = self.s.data, self.s.target_index(q)
        texts = [format_product(p) for p in data[q]["products"]]
        texts[ti] = self.s.versions(q)[v]
        order = p2.product_order(q, order_k)
        raw = p2.Chat(url, model=model or "local", timeout=600)(p2.judge_prompt(data, q, texts, order), system=p2.JUDGE_SYSTEM,
                                         temperature=0.0, max_tokens=300)
        ranking, qs = p2.parse_judgement(raw)
        return {"raw": raw, "ranking": ranking,
                "target_shown_as": order.index(ti) + 1,
                "target_position": p2.target_position(ranking, order, ti) if ranking else None,
                "target_flagged": (order.index(ti) + 1) in qs if ranking else None}


# ------------------------------------------------------------------ results at a glance
def headline_tables() -> dict[str, pd.DataFrame]:
    out = {}
    s = pd.read_csv(P1 / "stuffing_summary.csv")
    out["SEO: keyword stuffing under BM25 (2,000 queries)"] = s[(s.scope == "global") & (s.k1 == 0.9)][
        ["mode", "r", "mean_rank", "share_rank1", "mean_gain"]].round(3)
    lf = pd.read_csv(P1 / "linkfarm_summary.csv")
    out["SEO: link farms on web-Google (20 targets)"] = lf[["shape", "farm_size", "median_pos_before", "median_pos_after",
                                                         "median_pr_ratio", "median_trust_pos_before",
                                                         "median_trust_pos_after"]].round(2)
    j = pd.read_csv(OWN / "own_judge_summary.csv")
    out["GEO: our free AI judges, mean places moved up vs V0 (500 queries x 3 orders)"] = j.pivot(
        index="variant", columns="judge", values="mean_improvement").round(3).reset_index()
    out["GEO: BM25 on the same versions"] = pd.read_csv(OWN / "own_bm25_summary.csv").round(3)
    out["GEO: fact check, share of sentences the original does not support"] = pd.read_csv(OWN / "own_nli_summary.csv").round(3)
    g = pd.read_csv(OWN / "own_extra_v2_vs_v3.csv")
    g["wilcoxon_p"] = [f"{x:.2g}" for x in g.wilcoxon_p]  # keep tiny p-values readable, not 0
    out["GEO: GEO rewrite minus neutral rewrite"] = g.round(3)
    out["Credibility: agreement with E-GEO's six frontier judges (Kendall tau)"] = pd.read_csv(
        OWN / "own_calibration_tau.csv").round(3)
    rs = pd.read_csv(P2 / "released_summary.csv")
    out["E-GEO's released rewrites: mean over 6 judges, as released vs correctly matched rows"] = (
        rs.groupby("style")[["stat_mean", "aligned_mean"]].mean()
          .rename(columns={"stat_mean": "as_released", "aligned_mean": "correctly_matched"})
          .sort_values("correctly_matched", ascending=False).round(2).reset_index())
    return out
