#!/usr/bin/env bash
# Lucene BM25 reference run with Anserini 2.4.0 (needs Java 21). Run from the repo root
# after p1_step1_ranking_ladder.py. Writes the data/anserini inputs first.
set -euo pipefail
JAR=tools/anserini-2.4.0-fatjar.jar
mkdir -p data/anserini/collection
python - <<'PY'
import json, pandas as pd
c = pd.read_parquet("data/scifact/corpus/corpus-00000-of-00001.parquet")
q = pd.read_parquet("data/scifact/queries/queries-00000-of-00001.parquet")
qr = pd.read_csv("data/scifact-qrels/test.tsv", sep="\t", dtype=str)
with open("data/anserini/collection/docs.jsonl", "w") as f:
    for r in c.itertuples():
        f.write(json.dumps({"id": r._1, "contents": (r.title or "") + " " + (r.text or "")}) + "\n")
with open("data/anserini/topics.tsv", "w") as f:
    for r in q[q._id.isin(set(qr["query-id"]))].itertuples():
        f.write(f"{r._1}\t{' '.join(r.text.split())}\n")
with open("data/anserini/qrels.test.txt", "w") as f:
    for a, b, s in qr.itertuples(index=False):
        f.write(f"{a} 0 {b} {s}\n")
PY
java -cp $JAR io.anserini.index.IndexCollection -collection JsonCollection -input data/anserini/collection \
  -index data/anserini/index -generator DefaultLuceneDocumentGenerator -threads 4 -storePositions -storeDocvectors
for cfg in "0.9 0.4" "1.2 0.75"; do
  set -- $cfg
  java -cp $JAR io.anserini.search.SearchCollection -index data/anserini/index -topics data/anserini/topics.tsv \
    -topicReader TsvString -output results/p1/runs/f_anserini_lucene_k${1}_b${2}.trec -bm25 -bm25.k1 $1 -bm25.b $2 -hits 1000
done
for r in results/p1/runs/*.trec; do
  echo "$(basename $r): $(java -cp $JAR trec_eval -c -m ndcg_cut.10 -m map_cut.100 -m recall.100 data/anserini/qrels.test.txt $r | awk '{printf "%s=%s ",$1,$3}')"
done
