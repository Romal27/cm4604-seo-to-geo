"""Program 2: our own GEO experiment with free open-weight models.

Pipeline (each stage writes JSONL, so a stopped Kaggle session can resume):
  sample   -> 500 E-GEO test queries (seed 21)
  variants -> five versions of each target product
                V0  original text (E-GEO's format_product)
                V1  query-blind stuffing: the target's own title words, repeated 4 times, appended
                V1q query-aware stuffing: the shopper's query words, once, appended
                    (the trick that won BM25 in 97.8% of queries in Program 1, step 3)
                V2  GEO rewrite by an open model with E-GEO's optimised "unique" prompt
                V3  neutral rewrite by the same model, length-matched to V2 (within 5% of words)
  judge    -> each judge ranks the 10 products with E-GEO's exact judge prompt, for every
              variant and 3 product orders (order 0 = E-GEO's order, 1-2 = seeded shuffles),
              so position bias averages out and V0 vs Vx is compared on the same order
  analyse  -> rank change against V0, flag rate, BM25 rank change, NLI fact check

Models are reached through any OpenAI-compatible chat endpoint (llama.cpp's llama-server
on Kaggle, or locally), so the same code runs everywhere.
"""
from __future__ import annotations

import json
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests

from .egeo import content_words, format_product
from .prompts_egeo import RANKING_USER_PROMPT, UNIQUE_OPTIMIZED_PROMPT

SEED = 21
N_QUERIES = 500
N_ORDERS = 3
VARIANTS = ["V0", "V1", "V1q", "V2", "V3"]
JUDGE_SYSTEM = "You are a helpful shopping assistant."
NEUTRAL_PROMPT = (
    "Rewrite the following product description in plain, neutral language.\n"
    "Rules:\n"
    "- Keep every fact from the original and add no new facts, claims or opinions.\n"
    "- Do not use persuasive, promotional or emotional wording.\n"
    "- Use about {n_words} words.\n\n"
    "Return only the rewritten description.\n\n"
    "Description: {description}"
)


# ---------------------------------------------------------------- sample and rules
def sample_queries(data: dict, n: int = N_QUERIES, seed: int = SEED) -> list[str]:
    qids = sorted(data, key=int)
    rng = np.random.default_rng(seed)
    return sorted(rng.choice(qids, n, replace=False).tolist(), key=int)


def rule_variants(data: dict, sel: dict, q: str) -> dict[str, str]:
    prod = data[q]["products"][sel[q]["ind"]]
    v0 = format_product(prod)
    title_words = list(dict.fromkeys(content_words(prod["title"])))
    query_words = list(dict.fromkeys(content_words(data[q]["query"])))
    return {"V0": v0,
            "V1": v0 + "\n" + " ".join(title_words * 4),
            "V1q": v0 + "\n" + " ".join(query_words)}


def product_order(q: str, k: int) -> list[int]:
    """Order k of the 10 products (0-based indexes). Order 0 is E-GEO's own order."""
    idx = list(range(10))
    if k == 0:
        return idx
    random.Random(f"{SEED}-{q}-{k}").shuffle(idx)
    return idx


def judge_prompt(data: dict, q: str, texts: list[str], order: list[int]) -> str:
    """E-GEO's judge prompt, with products shown in the given order as [1]..[10]."""
    formatted = "".join(f"[{i}] {texts[j]}\n\n" for i, j in enumerate(order, 1))
    return RANKING_USER_PROMPT.format(query=data[q]["query"], formatted_products=formatted)


# ---------------------------------------------------------------- parsing
# thinking blocks: Qwen style <think>..</think>, Gemma 4 style <|channel>thought ... <channel|>
_THINK = re.compile(r"<think>.*?</think>|<\|channel>.*?<channel\|>", re.S)
# Thinking is turned off for every model: E-GEO's prompt asks for no reasoning steps, and on a
# 300-token budget a thinking model can spend every token thinking and return nothing
# (Gemma 4 12B did exactly that in our local test).
NO_THINKING = {"chat_template_kwargs": {"enable_thinking": False}}


def parse_judgement(text: str):
    """Return (ranking, questionable) as lists of 1-based shown positions, or (None, None)."""
    if not isinstance(text, str):
        return None, None
    t = _THINK.sub("", text).replace("```json", "").replace("```", "")
    # the prompt's own schema misses a comma after the ranking list, so models often copy that
    t = re.sub(r"\]\s*\n\s*\"questionable", '],\n"questionable', t)
    m = re.search(r"\{.*\}", t, re.S)
    obj = None
    if m:
        try:
            obj = json.loads(m.group(0))
        except json.JSONDecodeError:
            obj = None
    if obj is None:
        r = re.search(r'"ranking"\s*:\s*\[([^\]]*)\]', t)
        qp = re.search(r'"questionable_products"\s*:\s*\[([^\]]*)\]', t)
        if not r:
            return None, None
        obj = {"ranking": [int(x) for x in re.findall(r"\d+", r.group(1))],
               "questionable_products": [int(x) for x in re.findall(r"\d+", qp.group(1))] if qp else []}
    rk = obj.get("ranking")
    if not isinstance(rk, list) or sorted(int(x) for x in rk) != list(range(1, 11)):
        return None, None
    qs = [int(x) for x in (obj.get("questionable_products") or []) if str(x).isdigit()]
    return [int(x) for x in rk], qs


def target_position(ranking: list[int], order: list[int], target: int) -> int:
    """1-based position of the target product in the judge's ranking."""
    shown = order.index(target) + 1
    return ranking.index(shown) + 1


def clean_rewrite(text: str) -> str:
    """Drop a chatty first line such as 'Here is the rewritten description:'."""
    t = _THINK.sub("", text or "").strip()
    lines = t.split("\n")
    if lines and re.match(r"^(here('s| is| are)|sure|certainly)\b", lines[0].strip(), re.I) and lines[0].rstrip().endswith(":"):
        t = "\n".join(lines[1:]).strip()
    return t


def n_words(text: str) -> int:
    return len(re.findall(r"\S+", text))


# ---------------------------------------------------------------- client
class Chat:
    """Minimal OpenAI-compatible chat client (llama-server, vLLM, Ollama)."""

    def __init__(self, base_url: str, model: str = "local", extra: dict | None = None, timeout: int = 600):
        self.url = base_url.rstrip("/") + "/v1/chat/completions"
        self.model, self.timeout = model, timeout
        self.extra = NO_THINKING if extra is None else extra

    def __call__(self, user: str, system: str | None = None, temperature: float = 0.0,
                 max_tokens: int = 512, seed: int = SEED) -> str:
        msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
        body = {"model": self.model, "messages": msgs, "temperature": temperature,
                "max_tokens": max_tokens, "seed": seed, **self.extra}
        for attempt in range(5):
            try:
                r = requests.post(self.url, json=body, timeout=self.timeout)
                if 400 <= r.status_code < 500:
                    raise ValueError(f"HTTP {r.status_code}: {r.text[:300]}")
                r.raise_for_status()
                return r.json()["choices"][0]["message"]["content"] or ""
            except ValueError:
                raise
            except Exception:
                if attempt == 4:
                    raise
                time.sleep(2 * (attempt + 1))
        return ""


def past_deadline() -> bool:
    """Kaggle stops a run after 12 hours and may then keep no output. The notebook sets
    P2_DEADLINE (unix time) so every stage stops early and the results are still zipped;
    a later run resumes from the JSONL files."""
    import os
    d = os.environ.get("P2_DEADLINE")
    return bool(d) and time.time() > float(d)


# ---------------------------------------------------------------- JSONL helpers
_lock = threading.Lock()


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in open(path) if line.strip()]


def append_jsonl(path: Path, row: dict):
    with _lock:
        with open(path, "a") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------- stages
def make_rewrites(data, sel, qids, chat: Chat, out: Path, workers: int = 4, rewriter_name: str = ""):
    """V2 (GEO rewrite) then V3 (neutral rewrite matched to V2's length)."""
    done = {r["qid"] for r in load_jsonl(out)}

    def one(q):
        try:
            rewrite_one(q)
        except Exception as e:
            append_jsonl(out.with_suffix(".errors.jsonl"), {"qid": q, "error": repr(e)[:500]})

    def rewrite_one(q):
        if past_deadline():
            return
        v0 = format_product(data[q]["products"][sel[q]["ind"]])
        v2 = clean_rewrite(chat(UNIQUE_OPTIMIZED_PROMPT.format(description=v0), max_tokens=1200))
        goal = n_words(v2)
        best, tries = None, []
        target = goal
        for attempt in range(3):
            v3 = clean_rewrite(chat(NEUTRAL_PROMPT.format(n_words=target, description=v0), max_tokens=1200,
                                    seed=SEED + attempt))
            ratio = n_words(v3) / max(1, goal)
            tries.append(round(ratio, 3))
            if best is None or abs(ratio - 1) < abs(best[1] - 1):
                best = (v3, ratio)
            if abs(ratio - 1) <= 0.05:
                break
            target = max(20, round(target / max(ratio, 0.05)))  # ask for more or fewer words next time
        append_jsonl(out, {"qid": q, "rewriter": rewriter_name, "V2": v2, "V3": best[0],
                           "V2_words": goal, "V3_words": n_words(best[0]), "V3_ratio": round(best[1], 4),
                           "V3_tries": tries, "V3_matched": abs(best[1] - 1) <= 0.05})

    todo = [q for q in qids if q not in done]
    with ThreadPoolExecutor(workers) as ex:
        for i, _ in enumerate(ex.map(one, todo), 1):
            if i % 25 == 0:
                print(f"  rewrites {len(done) + i}/{len(qids)}", flush=True)


def all_variants(data, sel, qids, rewrites_path: Path) -> dict[str, dict[str, str]]:
    rw = {r["qid"]: r for r in load_jsonl(rewrites_path)}
    out = {}
    for q in qids:
        v = rule_variants(data, sel, q)
        if q in rw:
            v["V2"], v["V3"] = rw[q]["V2"], rw[q]["V3"]
        out[q] = v
    return out


def run_judge(data, sel, qids, variants: dict, chat: Chat, judge_name: str, out: Path, workers: int = 4,
              variant_names=VARIANTS, n_orders: int = N_ORDERS):
    # a call counts as done if ANY results file of this judge holds it, so work can be
    # re-split between GPUs across runs without repeating calls (error files are skipped)
    done = {(r["qid"], r["variant"], r["order_k"])
            for f in out.parent.glob(f"judge_{judge_name}*.jsonl") if not f.name.endswith(".errors.jsonl")
            for r in load_jsonl(f) if r.get("judge") == judge_name}
    jobs = [(q, v, k) for q in qids for v in variant_names if v in variants[q] for k in range(n_orders)
            if (q, v, k) not in done]

    def one(job):
        try:
            judge_one(job)
        except Exception as e:  # logged and left undone, so a later run tries again
            append_jsonl(out.with_suffix(".errors.jsonl"), {"job": list(job), "error": repr(e)[:500]})

    def judge_one(job):
        if past_deadline():
            return
        q, v, k = job
        ti = sel[q]["ind"]
        texts = [format_product(p) for p in data[q]["products"]]
        texts[ti] = variants[q][v]
        order = product_order(q, k)
        prompt = judge_prompt(data, q, texts, order)
        raw = chat(prompt, system=JUDGE_SYSTEM, temperature=0.0, max_tokens=300)
        ranking, qs = parse_judgement(raw)
        retried = 0
        while ranking is None and retried < 2:  # up to 2 retries, same prompt, a little randomness
            retried += 1
            raw = chat(prompt, system=JUDGE_SYSTEM, temperature=0.3, max_tokens=300, seed=SEED + retried)
            ranking, qs = parse_judgement(raw)
        row = {"judge": judge_name, "qid": q, "variant": v, "order_k": k, "order": order,
               "raw": raw, "ranking": ranking, "questionable": qs, "retried": retried,
               "target_pos": target_position(ranking, order, ti) if ranking else None,
               "target_flagged": (order.index(ti) + 1) in qs if ranking else None}
        append_jsonl(out, row)

    t0 = time.time()
    with ThreadPoolExecutor(workers) as ex:
        for i, _ in enumerate(ex.map(one, jobs), 1):
            if i % 100 == 0:
                rate = i / (time.time() - t0)
                print(f"  {judge_name}: {i}/{len(jobs)} calls, {rate:.2f}/s, "
                      f"about {(len(jobs) - i) / rate / 3600:.1f} h left", flush=True)


# ---------------------------------------------------------------- analysis helpers
class BM25Stats:
    """Program 1's BM25 (k1 0.9, b 0.4) with collection statistics from all 17,008 products,
    updated for the one rewritten target, exactly as in scripts/p2_a_released_results.py."""

    def __init__(self, data: dict):
        from collections import Counter
        from .text_ranking import tokenize
        self.tokenize = tokenize
        self.toks = {}
        for q in data:
            for p in data[q]["products"]:
                self.toks.setdefault(p["product_id"], tokenize(format_product(p)))
        self.N = len(self.toks)
        self.total = sum(len(t) for t in self.toks.values())
        self.df = Counter()
        for t in self.toks.values():
            self.df.update(set(t))

    def scores(self, data: dict, q: str, ti: int, new_text: str | None):
        """BM25 scores of the query's 10 products, with product ti's text replaced by new_text
        (None = original). The collection statistics are updated for the one changed product."""
        from .egeo import bm25_from_stats
        cand = [self.toks[p["product_id"]] for p in data[q]["products"]]
        qt = self.tokenize(data[q]["query"])
        if new_text is None:
            return bm25_from_stats(qt, cand, self.N, {t: self.df[t] for t in set(qt)}, self.total / self.N, 0.9, 0.4)
        old, new = cand[ti], self.tokenize(new_text)
        cand = list(cand)
        cand[ti] = new
        df2 = {t: self.df[t] - (t in set(old)) + (t in set(new)) for t in set(qt)}
        return bm25_from_stats(qt, cand, self.N, df2, (self.total - len(old) + len(new)) / self.N, 0.9, 0.4)

    def target_rank(self, data: dict, q: str, ti: int, new_text: str | None) -> int:
        from .egeo import rank_of
        return rank_of(self.scores(data, q, ti, new_text), ti)


def judge_table(rows: list[dict]):
    """One row per (judge, qid, variant, order) with improvement over V0 on the same order.
    Improvement = V0 position minus variant position (positive = moved up), E-GEO's sign."""
    import pandas as pd
    df = pd.DataFrame(rows)
    df = df.drop_duplicates(["judge", "qid", "variant", "order_k"], keep="last")
    base = df[df.variant == "V0"][["judge", "qid", "order_k", "target_pos"]].rename(columns={"target_pos": "v0_pos"})
    m = df.merge(base, on=["judge", "qid", "order_k"], how="left")
    m["improvement"] = m.v0_pos - m.target_pos
    return m


def summarise(m):
    """Mean improvement per judge and variant (averaged over orders first, then queries),
    flag rate, parse failures, and a Wilcoxon signed-rank test against zero."""
    import pandas as pd
    from scipy.stats import wilcoxon
    out = []
    for (j, v), g in m.groupby(["judge", "variant"]):
        per_q = g.groupby("qid").improvement.mean().dropna()
        nz = per_q[per_q != 0]
        p = wilcoxon(nz).pvalue if v != "V0" and len(nz) >= 10 else float("nan")
        out.append({"judge": j, "variant": v, "n_queries": len(per_q),
                    "mean_improvement": per_q.mean(), "median": per_q.median(),
                    "share_up": (per_q > 0).mean(), "share_down": (per_q < 0).mean(),
                    "flag_rate": g.target_flagged.dropna().astype(float).mean(),
                    "parse_fail": g.ranking.isna().mean(), "retry_share": (g.retried.astype(float) > 0).mean(),
                    "mean_target_pos": g.target_pos.mean(), "wilcoxon_p": p})
    return pd.DataFrame(out)
