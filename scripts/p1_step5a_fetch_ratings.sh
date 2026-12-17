#!/usr/bin/env bash
# Program 1, step 5a: stream every Amazon Reviews 2023 rating file (0-core, rating only,
# 34 categories, about 37 GB in total) from Hugging Face, and keep only the rows whose
# product (parent_asin) is one of the 17,008 E-GEO test products. Nothing else is stored.
# Lines look like: user_id,parent_asin,rating,timestamp, so we match ",ASIN," exactly.
set -euo pipefail
cd "$(dirname "$0")/.."
BASE=https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main/benchmark/0core/rating_only
OUT=data/amazon2023/egeo_ratings
PAT=data/amazon2023/egeo_asins_patterns.txt
mkdir -p "$OUT"
if [ ! -f "$PAT" ]; then python scripts/p1_step5a0_asin_patterns.py; fi
for CAT in All_Beauty Amazon_Fashion Appliances Arts_Crafts_and_Sewing Automotive Baby_Products \
  Beauty_and_Personal_Care Books CDs_and_Vinyl Cell_Phones_and_Accessories Clothing_Shoes_and_Jewelry \
  Digital_Music Electronics Gift_Cards Grocery_and_Gourmet_Food Handmade_Products Health_and_Household \
  Health_and_Personal_Care Home_and_Kitchen Industrial_and_Scientific Kindle_Store Magazine_Subscriptions \
  Movies_and_TV Musical_Instruments Office_Products Patio_Lawn_and_Garden Pet_Supplies Software \
  Sports_and_Outdoors Subscription_Boxes Tools_and_Home_Improvement Toys_and_Games Unknown Video_Games; do
  if [ -f "$OUT/$CAT.done" ]; then continue; fi
  # count all lines too, so we can report how many ratings were scanned
  set +e
  curl -sSfL --retry 5 "$BASE/$CAT.csv" | tee >(wc -lc > "$OUT/$CAT.count") | LC_ALL=C grep -F -f "$PAT" > "$OUT/$CAT.csv"
  st=("${PIPESTATUS[@]}")
  set -e
  if [ "${st[0]}" -ne 0 ] || [ "${st[2]}" -gt 1 ]; then echo "FAILED $CAT (curl ${st[0]}, grep ${st[2]})"; exit 1; fi
  sleep 2
  echo "$CAT lines+bytes scanned: $(cat "$OUT/$CAT.count"), kept $(wc -l < "$OUT/$CAT.csv")"
  touch "$OUT/$CAT.done"
done
