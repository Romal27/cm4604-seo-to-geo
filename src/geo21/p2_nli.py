"""Fact check for Program 2 rewrites with a free NLI model (DeBERTa-v3-large, MoritzLaurer).

For every sentence of a text (the hypothesis) we ask: does some part of the ORIGINAL product
text (the premise) entail it? The original is cut into chunks of whole sentences that fit the
model, and a sentence counts as supported when its best entailment probability over all
chunks is at least 0.5. A sentence counts as contradicted when it is not supported and some
chunk contradicts it with probability at least 0.5.

V0 (the original checked against itself) is the sanity baseline: almost all of its sentences
must come out supported, or the method is too strict.
"""
from __future__ import annotations

import re
from pathlib import Path

from .p2 import append_jsonl, load_jsonl

NLI_MODEL = "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"
_SENT = re.compile(r"(?<=[.!?])\s+|\n+")


def sentences(text: str, min_words: int = 3) -> list[str]:
    """Claim-like sentences. Markdown marks are removed, and short headings
    ("Common Use Cases", "Key features:") are skipped because they state no fact."""
    out = []
    for s in _SENT.split((text or "").replace("**", "").replace("__", "")):
        s = s.strip(" -*•#\t")
        n = len(s.split())
        if n < min_words:
            continue
        if min_words > 1 and (s.endswith(":") or (n <= 6 and s[-1:] not in ".!?")):
            continue
        out.append(s)
    return out


def premise_chunks(text: str, tok, max_tokens: int = 320) -> list[str]:
    chunks, cur = [], []
    for s in sentences(text, min_words=1):
        trial = " ".join(cur + [s])
        if cur and len(tok(trial, add_special_tokens=False)["input_ids"]) > max_tokens:
            chunks.append(" ".join(cur))
            cur = [s]
        else:
            cur.append(s)
    if cur:
        chunks.append(" ".join(cur))
    return chunks or [text[:2000]]


def run_nli(qids, originals: dict, variants: dict, out: Path, which=("V0", "V2", "V3"), batch: int = 32):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(NLI_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(NLI_MODEL).to(dev).eval()
    if dev == "cuda":
        model = model.half()
    lab = {v.lower(): k for k, v in model.config.id2label.items()}
    ent, con = lab["entailment"], lab["contradiction"]
    done = {(r["qid"], r["variant"]) for r in load_jsonl(out)}

    for i, q in enumerate(qids, 1):
        try:
            _nli_query(q, originals, variants, which, done, tok, model, dev, ent, con, batch, out)
        except Exception as e:  # logged; a later run retries it
            append_jsonl(out.with_suffix(".errors.jsonl"), {"qid": q, "error": repr(e)[:500]})
        if i % 50 == 0:
            print(f"  nli {i}/{len(qids)}", flush=True)


def _nli_query(q, originals, variants, which, done, tok, model, dev, ent, con, batch, out):
    import torch
    chunks = premise_chunks(originals[q], tok)
    for v in which:
        if (q, v) in done or v not in variants[q]:
            continue
        hyps = sentences(variants[q][v])
        pairs = [(c, h) for h in hyps for c in chunks]
        pe, pc = [], []
        for k in range(0, len(pairs), batch):
            b = pairs[k:k + batch]
            enc = tok([p for p, _ in b], [h for _, h in b], truncation="longest_first", max_length=512,
                      padding=True, return_tensors="pt").to(dev)
            with torch.no_grad():
                pr = model(**enc).logits.float().softmax(-1).cpu()
            pe += pr[:, ent].tolist()
            pc += pr[:, con].tolist()
        nc = len(chunks)
        best_e = [max(pe[j * nc:(j + 1) * nc]) for j in range(len(hyps))]
        best_c = [max(pc[j * nc:(j + 1) * nc]) for j in range(len(hyps))]
        unsup = [h for h, e in zip(hyps, best_e) if e < 0.5]
        contra = [h for h, e, c in zip(hyps, best_e, best_c) if e < 0.5 and c >= 0.5]
        append_jsonl(out, {"qid": q, "variant": v, "n_sentences": len(hyps),
                           "n_unsupported": len(unsup), "n_contradicted": len(contra),
                           "unsupported_share": len(unsup) / len(hyps) if hyps else 0.0,
                           "unsupported": unsup[:20], "contradicted": contra[:20]})
