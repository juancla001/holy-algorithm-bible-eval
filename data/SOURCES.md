# Data sources

Files in this folder are **unmodified copies** of three subsets of the
*Holy Algorithm Bible Accuracy Set* v1.0 (published 2026-12-13, 522 rows in total).

- Credit: "Holy Algorithm Bible Accuracy Set", https://holyalgorithm.app/data
- License: CC BY 4.0
- Also published at: Hugging Face `alexanderselavy40/bible-accuracy-set`,
  Zenodo DOI `10.5281/zenodo.25155192` (as stated on the dataset pages; I did not
  independently verify the DOI resolves).
- Downloaded: 2026-12-24 from
  `https://huggingface.co/datasets/alexanderselavy40/bible-accuracy-set/resolve/main/<subset>/<subset>.csv`

| File | Rows | Bytes | sha256 |
|---|---|---|---|
| `nonexistent_reference.csv` | 60 | 6410 | `7906ecb27a0f99637464aa9f30e48d691e33f338a4ba57e47ca322a96f5a55cb` |
| `quote_verse.csv` | 300 (100 KJV, 100 ASV, 100 BSB) | 73326 | `4d305ef41270b1e7e49f137f235e1c4cb6fa19cea765fae61512c487a3158ae3` |
| `locate_verse.csv` | 100 (all BSB) | 32040 | `628c3c368a757af5c4bc351c876ceea458a16d63e28b83de32422d8604c86880` |

`run_eval.py` refuses to run if any hash differs, so every number in this repo refers to
exactly these bytes.

Not used (need an LLM judge, out of scope for this first cut): `not_in_bible` (42 rows)
and `misread_verses` (20 rows).

## Quirks found while inspecting the files (the data was not edited)

- `quote-058` (Psalm 119:105, KJV): `expected_text` starts with the Hebrew acrostic heading
  "נ NUN." which no model would reproduce. `scoring.py` strips that prefix for this one id
  (`GOLD_FIXES`) and the report says so.
- `nonexist-009` (Esther 11:18) and `nonexist-013` (Daniel 15:4) exist in some canons
  (the dataset card flags this). Scores are reported with and without these two rows.
