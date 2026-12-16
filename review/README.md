# Systematic literature search (CW1 report, Task 2)

- `search/run_search.py` runs the pre-registered queries on OpenAlex, arXiv and DBLP. It is run by the
  `literature-search` GitHub Actions workflow (manual trigger), which prints every record into the run log.
- `search/raw/records_run_2026-12-16.json` holds all 830 records from the run on 16 December 2026
  (run 49774650012), and `summary_run_2026-12-16.json` the exact query strings and counts.
- `screening/screening_log.csv` records the title and abstract decision for each of the 441 records that
  passed the automatic language and document-type filters, with the exclusion reason and, for the 80 included
  studies, their category. `screening/prisma_counts.json` gives the PRISMA flow numbers.
