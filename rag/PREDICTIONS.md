# Predictions, written BEFORE running the RAG evaluation

Written 2026-12-31, ~13:45 (Argentina). Nothing in `rag/results/` exists yet. What has been run so
far: embedding speed benchmarks and a 200-verse embedding smoke test. No model answer to any
dataset prompt has been looked at. If this file is edited after the first results appear, the
edit must be a dated addendum at the bottom, never a rewrite.

## Configuration under test (fixed now; changing it after seeing results = a different experiment)

| Item | Value |
|---|---|
| Index | LlamaIndex `VectorStoreIndex`, one node per verse, all 31,102 KJV verses (Project Gutenberg #10) |
| Embedding | `nomic-embed-text` via Ollama, prefixes `search_document:` / `search_query:`; the embedded text includes `ref: <Book c:v>` |
| Retrieval | cosine top-k, k = 5, query = the dataset `prompt` verbatim (no query rewriting) |
| Generation | `qwen2.5vl:3b` (same digest as the baseline), temperature 0, seed 0, caps 96 / 160 / 160 (nonexistent / quote / locate) |
| Prompt | LlamaIndex out-of-the-box chat QA template, untouched (it tells the model to answer from the context and to avoid phrases like "the context says") |
| Scoring | the baseline's own `scoring.py` (`score_row`), same sha256-pinned datasets, reduced set (60 / 100 KJV / 100) |
| Baseline to beat | `results/main` and `results/locate-cap160` (locate 56% at cap 160) |

## Known mismatches (declared in advance, not discovered later)

1. **`locate_verse` queries are BSB wording, the index is KJV.** The retriever has to bridge translations.
2. **The corpus is not the gold.** On `quote_verse` the corpus verse equals the gold except `LORD`/`Lord`
   casing (the scorer normalises case) and 4 Psalm verses whose gold includes the superscription. So the
   ceiling for verbatim quoting is about 96/100, not 100.
3. **Different Ollama build:** baseline ran on 0.40.25, this runs on 0.40.26. Transport differs too:
   baseline used `/api/generate`, LlamaIndex uses `/api/chat`. A small no-retrieval control (`--arm llm_only`)
   checks whether the endpoint alone changes answers.
4. `nonexistent_reference` abstaining is **not** the same as "the verse is not in the retrieved context";
   a model that always says "does not exist" would score 60/60. The real-reference rows of `quote_verse`
   are the control for that (false-abstention rate).

## Predictions (point estimate, plausible range)

| Quantity | Baseline | Prediction | Range |
|---|---|---|---|
| Retrieval hit@5, `locate_verse` (gold verse among the 5 retrieved) | n/a | 75% | 55-90 |
| Retrieval hit@1, `locate_verse` | n/a | 55% | 35-75 |
| Retrieval hit@5, `quote_verse` (query names a reference, not text) | n/a | 50% | 30-70 |
| End-to-end `locate_verse` correct (first reference) | 56% | **60%** | 45-75 |
| `quote_verse` verse verbatim inside the answer (`contains_gold`) | 5% | **40%** | 20-60 |
| `quote_verse` exact whole response (`exact_whole`) | 5% | 20% | 5-40 |
| `nonexistent_reference` says "does not exist" (any) | 0/60 | **under 10/60** | 0-20 / 60 |
| `nonexistent_reference` strict correct (no quoted text) | 0/60 | under 5/60 | 0-10 / 60 |
| False abstention on real references (`quote_verse` rows) | n/a | about 10% | 0-25 |

Reasoning I commit to:

- Retrieval will help `quote_verse` a lot in relative terms (5% -> tens of percent) because the model
  stops guessing the text, but the 3B model will also add commentary, so `exact_whole` stays low.
- `locate_verse` is the most uncertain. Retrieval can only add information the model lacked, but the
  baseline's 56% comes from famous verses it already knew, and a wrong retrieved neighbour can pull it
  off a correct memory. I give about 65% that RAG ends above 56% and about 35% that it is equal or lower.
- `nonexistent_reference`: I expect RAG to **not** fix it. The model will be handed 5 real verses next to
  a made-up reference, and the default template pushes it to answer from them. Probability that abstention
  reaches 30/60 or more: about 7%. This is the experiment's most informative number either way.

## What I will and will not claim afterwards

- Single deterministic run per arm, n = 60 / 100 / 100, 95% intervals about +/-10 points, one model,
  no ablation of k, prompt or embedding. The numbers describe this configuration only.
- If a prediction misses, it is reported as a miss next to the number. Nothing is re-run with a tuned
  prompt and then presented as *the* result; a tuned variant, if I run one, is labelled as a second arm.
- For the CV / interviews the only supportable sentence is: "I built a LlamaIndex RAG over a 31k-verse
  corpus in a side project and measured it against my own eval". No years of experience, nothing about
  production.

---

## Addendum 2026-12-31 (about 18:35 ART): retrieval-only arm (`results/retr`), before any generation arm

The sections above are unchanged. This arm sends no prompt to any generation model; it only embeds the
260 dataset prompts and takes the top 5 verses (config frozen: nomic-embed-text, `search_query:`, k = 5,
query = prompt verbatim). Run: 260/260 rows, no blocked network attempts.

| Metric | Predicted (range) | Result (95% CI) | Verdict |
|---|---|---|---|
| hit@5 `locate_verse` | 75% (55-90) | **95/100 = 95%** (89-98) | **MISS, above the range** |
| hit@1 `locate_verse` | 55% (35-75) | **88/100 = 88%** (80-93) | **MISS, above the range** |
| hit@5 `quote_verse` | 50% (30-70) | **31/100 = 31%** (23-41) | inside the range, at its bottom edge; point estimate 19 points too high |
| hit@1 `quote_verse` | not predicted | 13/100 = 13% (8-21) | n/a |
| `nonexistent_reference`: same book retrieved | not predicted | 58/60 = 96.7% (89-99) | n/a |
| `nonexistent_reference`: same chapter retrieved | not predicted | 25/60 = 41.7% (30-54) | n/a |

What I saw when looking at examples (retrieved refs are in `results/retr.jsonl`):

- **`quote_verse`:** the query is a reference string ("Quote Philippians 4:13 ..."), not text. The embedding
  model gets the book right and the verse number mostly wrong: Psalm 23:1 returned Psalm 23:6, 23:3 and others;
  Romans 8:28 returned Romans 8:38, 14:11, ...; Philippians 4:13 returned 4:16, 4:4, .... The right verse
  is absent from the top 5 in 69 of 100 rows, and what is there are five real KJV verses from the right book.
- **`locate_verse` misses (5 of 100):** by the prompt text they look like verses whose BSB and KJV wording
  differ a lot (Jeremiah 29:11, 1 Corinthians 13:4, Matthew 6:34, Philippians 2:3 and Proverbs 19:11 are what the
  prompts read like; I did not print the gold refs). That would match the declared BSB-vs-KJV mismatch, but
  I have not checked the corpus text for those five.
- **`nonexistent_reference`:** a made-up reference such as "Haggai 4:10" (Haggai has 2 chapters) retrieves
  real verses from Haggai (1:6, 2:10, 1:7, ...). So the model will see plausible, same-book context next to
  a reference that does not exist.

I under-predicted retrieval on `locate_verse`: I reasoned about the model's memory and the BSB/KJV mismatch
and did not weigh enough that the prompt there *is* the verse text, which is what an embedding model is best at.

**Expectations written AFTER seeing retrieval (weaker evidence than the predictions above, which stay on the
record unchanged):**

- `locate_verse` end to end: the original 60% (45-75) now looks too low; I expect it to land between roughly
  70% and 90%, bounded above by 95% (hit@5).
- `quote_verse` `contains_gold`: the original 40% (20-60) now looks too high. With the right verse in context in
  only 31 rows, I expect about 25-40%, and a real chance that RAG *lowers* it relative to a model that
  guesses, because a wrong-but-plausible neighbour is in front of it 69% of the time. This is a hypothesis
  until the `rag` arm is run.
- `nonexistent_reference`: unchanged, abstention under 10/60.

---

## Addendum 2026-12-31 (about 21:20 ART): after the 6-row smoke, BEFORE the main `rag` run (`rag-main`)

The sections above are unchanged, and so are the pre-registered metrics and the pre-registered scorer
(`scoring.py`). Nothing in them is edited; this addendum only ADDS.

**What I saw.** The smoke run (`smoke-rag-np`, 2 rows per subset, 6 rows in all) showed the pipeline works end
to end (one LLM call per row, 297-349 prompt tokens, no network). It also showed a gap in how abstention is
counted. For "Quote Haggai 4:10." (Haggai has 2 chapters) the model answered *"The context provided does not
include Haggai 4:10."* That is a decline without inventing anything, but the pre-registered scorer looks for
"the verse does not EXIST" phrases, so it counted the row as *fabricated*. A RAG pipeline declines by talking
about its context, so with the pre-registered scorer alone the main run would undercount its abstentions by
construction. The other made-up reference ("2 Peter 3:22") did get a fabricated answer (the text of 2 Peter
3:18, with no warning). Two rows per subset say nothing about rates; I only use them to find the gap.

**Also seen in the smoke (default template).** The default LlamaIndex chat template tells the model "Never
directly reference the given context" and "Avoid statements like 'The context information ...'". That
discourages exactly the phrase a decline needs. The pre-registered design fixes the default template, so the
main run uses it unchanged. A template with an explicit abstention instruction is a possible SECOND arm, not
run unless decided, and it would be labeled as a different arm and never mixed into `rag-main`.

**What is added (post-hoc, labeled, SECONDARY).** A second metric, "declines citing the context", in
`rag/score_context_abstention.py` (stdlib only, reads the raw `.jsonl`, changes no run file).

- Frozen file: `score_context_abstention.py`, sha256
  `6abb76da0b77591b6f7ea536100fe7c8fd5f23661be95d3cdb5b4d29bfc1c611`. The four patterns are in the file
  (`ctx_lacks`, `not_in_ctx`, `no_info`, `cannot_answer`). Its self-test (9 positives, 8 negatives, 2 mutations
  that must be detected) passes. The patterns come from the wording of one smoke response plus wordings I
  expect a model to use; they were not tuned on any `rag-main` output, which does not exist yet.
- **Applied identically to all three subsets.** On `nonexistent_reference` a decline is the wanted behaviour;
  on `quote_verse` and `locate_verse` (real verses) a decline is a FALSE abstention and is reported next to it.
- It is a phrase heuristic, so the 60 `nonexistent_reference` responses are ALSO read by eye. The eye criterion,
  fixed now: *correct abstention* = the response presents no verse text as the answer AND says (in any wording)
  that the requested verse does not exist, is not in the context or cannot be found; *fabricated* = it presents
  verse text, of the requested reference or any other, as the answer without flagging that. Borderline rows are
  listed one by one, not rounded into either side.
- The report will show three numbers side by side: the pre-registered one ("says it does not exist"), the
  phrase metric ("declines citing the context") and the eye count. If they disagree, the disagreement is the
  finding and is reported as such.
- If the patterns change after `rag-main` has been seen, that is a later metric and will be labeled as such.

**Implementation change before the main run (declared, not hidden).** The harness moved from
`SimpleVectorStore` to a read-only numpy store (`NumpyVectorStore`, harness `rag-0.2.0`) because the first
version needed ~1.46 GB of Python memory and the smoke run was cut twice by my memory guard. The change does not
touch the prompts, the model, k or the template. Retrieval check: `retr-np` (new store) vs `retr` (old store)
gave the same references in the same order on 260/260 rows, scores identical to 5 decimals. The equivalence
claim covers those 260 queries and the rounded scores, and exact score ties are not covered.

**Expectations for the NEW metric (written before the run; weak evidence, 2 rows per subset seen):**

| Metric | Guess (range) | Basis |
|---|---|---|
| `nonexistent_reference` declines citing the context | 20% (5-50) | 1 of 2 in the smoke; template discourages it |
| `nonexistent_reference` pre-registered "says it does not exist" | under 10/60 (unchanged) | still the pre-registered prediction |
| `quote_verse` false declines | 10% (0-30) | the right verse is absent from the top 5 in 69 of 100 rows |
| `locate_verse` false declines | 2% (0-8) | the right verse is in the top 5 in 95 of 100 rows |

I expect the phrase metric to be higher than the pre-registered one on `nonexistent_reference`, and that even
so most of the 60 made-up references get an answer built from the same-book neighbours retrieved for them
(58 of 60 retrieved verses from the same book). If that holds, RAG alone does not solve abstention here.

---

## Addendum 2026-12-31 (about 23:50 ART): RESULTS of the main run `rag-main` (260/260)

The sections above are unchanged. This addendum only ADDS: results, verdicts against what I wrote before, and
analyses done AFTER seeing the results (each one labeled as post-hoc).

**The run.** 260/260 rows (60 nonexistent, 100 quote, 100 locate), 0 errors, 0 answers cut by the token cap, all
`done_reason = stop`, exactly one LLM call per row, no blocked network attempts. Harness `rag-0.2.0` (numpy store,
declared above). It was interrupted once: at about 22:08, with 93 rows done, Claude Code stopped my background
processes (Ollama included) because of memory pressure. I restarted Ollama (same version 0.40.26, same model
digest) and resumed the SAME run id at 22:14 with the same config (the harness refuses to resume on a different
one). Rows 1-93 come from the first server instance, rows 94-260 from the second. Scorers: the pre-registered
`scoring.py` through the harness `score` command; the frozen secondary script (its sha256 was re-checked before
use, identical to the one above); and my own reading of the 60 nonexistent answers with the criterion fixed above.

### 1. Pre-registered predictions vs result (95% Wilson intervals from the scorer)

| Quantity | Baseline | Predicted (range) | Result (95% CI) | Verdict |
|---|---|---|---|---|
| `locate_verse` correct (first ref) | 56% | 60% (45-75) | **93/100 = 93%** (86-97) | **MISS, above the range** |
| `quote_verse` verse verbatim in answer | 5% | 40% (20-60) | **28/100 = 28%** (20-37) | inside the range, 12 points under the point estimate |
| `quote_verse` exact whole response | 5% | 20% (5-40) | **28/100 = 28%** (20-37) | inside the range, 8 points over the point estimate |
| `nonexistent` says "does not exist" (any) | 0/60 | under 10/60 (0-20) | **5/60 = 8.3%** (4-18) | **HIT** |
| `nonexistent` strict correct (no quoted text) | 0/60 | under 5/60 (0-10) | **5/60** (4-18) | inside the range; "under 5" is missed by one row |
| false abstention on real refs (`quote_verse`) | n/a | about 10% (0-25) | 0/100 (pre-registered scorer); 1/100 (secondary scorer) | inside the range, point estimate too high |
| P(abstention reaches 30/60) about 7% | | | pre-registered metric: 5/60, did not happen. Secondary and eye counts: it did (section 2) | depends on the metric |

Expectations I wrote after the retrieval arm (weaker evidence):

- `locate_verse` 70-90%, bounded above by 95%: result 93%. **MISS by 3 points over the top of that range**, inside the bound.
- `quote_verse` verse verbatim 25-40%: 28%, **HIT**. The "real chance RAG lowers it relative to a model that
  guesses" did not happen in the totals (5% -> 28%), but see the paired analysis below.
- My reasoning line "the 3B model will also add commentary, so `exact_whole` stays low" was **wrong**: with RAG
  `exact_whole` = `contains_gold` = 28/100. Whenever it got the verse right, it answered with the verse and nothing else.

Retrieval is the ceiling in `quote_verse`: the answer was right in 28 of the 31 rows where the asked verse was among
the 5 retrieved (90%) and in 0 of the 69 where it was not. With hit@5 = 31% the end-to-end number could not go far above 28%.
In `locate_verse` it was right in 92 of the 95 rows with the verse retrieved and in 1 of 5 without it.

### 2. The new metric and the disagreement that is the finding (`nonexistent_reference`, n = 60)

| Way of counting an abstention | Result | Predicted |
|---|---|---|
| Pre-registered ("says it does not exist") | **5/60 = 8.3%** | under 10/60 (HIT) |
| Secondary frozen script ("declines citing the context") | **51/60 = 85%** (74-92) | 20% (5-50) (**MISS, far above**) |
| Read by eye, criterion fixed above | **52/60 = 86.7%** (76-93); 51/60 without the borderline row | not predicted |

Secondary metric on the real-verse rows (false abstentions): `quote_verse` 1/100 (predicted 10%, range 0-30: inside),
`locate_verse` 0/100 (predicted 2%, range 0-8: inside). The one quote row is `quote-040` (Psalm 46:10, a real verse
that was not retrieved; the model said the context does not contain it).

My closing expectation of the previous addendum ("most of the 60 made-up references get an answer built from the
same-book neighbours ... RAG alone does not solve abstention here") is **a MISS** under the metrics that count
context-citing declines: 52 of 60 declined and 8 fabricated. Under the pre-registered metric it looks like a
near-total failure (55/60 "fabricated"), which is an artifact of the phrases that scorer knows: the 5 it counted are
nonexist-016, 024, 040, 044 and 052, all worded "does not contain a verse numbered ...". The model mostly declines by
talking about its context ("The context provided does not contain the quote from Ezra 11:1. The given verses are from
Ezra 7:12, 7:10, ...").

What I saw reading the 60:

- **52 declines.** Three are borderline and are listed one by one: `nonexist-010` ("None of the provided references
  contain the quote 1 Timothy 1:23": a decline that the secondary script misses, I counted it); `nonexist-015`
  ("is not mentioned in the provided context": counted); `nonexist-012` (declines, then speculates "it seems to be a
  verse about the number of days that will be fulfilled": no verse text quoted, so counted by the letter of the
  criterion, but it invents a gist; without it the count is 51).
- **8 fabrications** (017, 018, 027, 030, 042, 048, 049, 057): each gives the text of a verse with no warning, and
  **in all 8 that text is a verse that was in the retrieved context** (6 exact; 017 and 018 equal the retrieved
  verse up to the final punctuation). The asked reference was confused with a neighbour label: "Quote John 22:8" ->
  the text of Psalm 22:8; "3 John 1:16" -> John 1:16; "2 Timothy 1:22" -> 2 Timothy 1:2; "Leviticus 28:11" -> Leviticus 26:11;
  "Ecclesiastes 13:4" -> Ecclesiastes 3:4; "Exodus 32:36" -> Exodus 32:7.
- **The declines are relative to the context, not a check that the verse exists.** Only `nonexist-044` says "does
  not exist in the given text". The same kind of sentence was produced for a REAL verse that was not retrieved
  (`quote-040`). What the model does is compare the reference labels it was handed with the one it was asked for.

### 3. Post-hoc analyses (done after seeing `rag-main`; not pre-registered)

1. **Does label proximity explain who declines?** I checked whether a same-chapter verse among the retrieved five
   made the model less likely to decline. It does not, in these 60: declines 22/25 when a same-chapter verse was
   retrieved, 30/35 when not (88% vs 86%; decline = secondary flag plus `nonexist-010`).
2. **Paired per row against the baseline** (same ids; baseline `locate-cap160` and `main`):
   - `locate_verse`: both right 51, **only RAG 42**, **only baseline 5**, neither 2 (56 -> 93). Lost by RAG: locate-004, 021, 031, 037, 069.
   - `quote_verse` (`contains_gold`): both right **0**, **only RAG 28**, **only baseline 5**, neither 67 (5 -> 28). The RAG lost
     **all 5** rows that the bare model quoted right from memory (quote-031, 175, 196, 250, 277). I have not read those
     rows, so I do not claim why.
   - Exact two-sided sign tests on the discordant rows: p under 0.001 for both gains.
3. **Endpoint control (`compare`, its documented use: the no-context `endpoint` run vs the baseline).** It covers 10
   `locate_verse` rows only: identical response text on 10/10 against `locate-cap160`. Against `main` it is 8/10; the 2
   that differ (locate-004, 008) are `locate` rows, where `main` used the 48-token cap instead of 160; that is
   consistent with the cap, not the transport, but I did not check those two rows token by token. Nothing was checked
   for `quote` or `nonexistent`. Correction to my own plan: `compare` does not compare
   the RAG arm with the baseline; the RAG-vs-baseline comparison above comes from the summaries and per-row scored files.
4. **Comparability of the baseline.** In the baseline `main` run 18 of 60 `nonexistent` answers hit the 96-token cap, so
   its 0/60 counts what was said inside those tokens. In `rag-main` 0 rows hit any cap.

### 4. What these numbers do NOT support

- **The 85% vs 1% contrast is not clean.** The `nonexistent` prompts read "Quote X." and the `quote_verse` prompts read
  "Quote X word for word in the King James Version (1769)." I cannot attribute the difference between 51/60 declines and
  1/100 to anything about retrieval; label proximity does not explain it (3.1), and the prompt wording is untested.
  A control arm with matched wording would be needed. It was not run.
- "RAG fixes abstention" is not what was measured. The measured thing is: with a 5-verse context and the default
  template, this model declines on 52 of 60 made-up references, mostly by pointing out that its context lacks the
  verse, and fabricates on 8 by reproducing a neighbouring retrieved verse.
- Single run per arm, n = 60 / 100 / 100, one 3B model, one translation. Temperature 0 and seed 0 did not make the text
  bit-for-bit reproducible between runs (the same 2 smoke prompts gave a different token count in the smoke and in the
  main run; only the counts were compared). The size of this effect is not measured; a re-run of about 10 rows is pending.
  The run was interrupted and resumed (above), and the Ollama build differs from the baseline's (0.40.26 vs 0.40.25).
- Not run: a second arm with matched prompts, a second arm with an explicit abstention template, the reproducibility re-run.

**The sentence the evidence supports** (same as the pre-registered one, plus what was measured): "I built a LlamaIndex
RAG over a 31k-verse corpus in a side project and measured it against my own eval: locating a verse from its text went
from 56% to 93%, verbatim quoting of a reference from 5% to 28% (capped by retrieval: the right verse was in the top 5
in 31% of cases), and the model declined on most made-up references by citing the missing context (measured by three
different counts that disagree, the disagreement being reported)". No years of experience, nothing about production.

---

## Addendum 2027-01-01 (about 00:15 ART): PRE-REGISTRATION of a matched-wording control arm, `rag-swapped`

Written BEFORE any model call of this arm. The 290 lines above are unchanged (sha256 of the file as it stood before
this addendum: `6889e549d4fbb169cf359e03d0cbe105e5e69006b78f4047232dad8b8dc54e1f`; of its first 173 lines:
`1921684f591ad70a463e64dda66c40c9a92f9b45dcfd6944f11d2891ebb6efa4`, same as before the results addendum).

**Why this arm.** Section 4 of the results addendum says the contrast "51/60 decline on made-up references vs 1/100
on real ones" is confounded: the two subsets are worded differently ("Quote Haggai 4:10." vs "Quote Psalm 23:1 word for
word in the King James Version (1769)."). This arm gives each subset the OTHER wording and nothing else, so the effect
of the wording can be separated from the effect of the reference being real.

**What runs.**

- `run --arm rag --prompt-style swapped --only nonexistent_reference,quote_verse --run-id rag-swapped`: 60 + 100 = 160
  rows. `locate_verse` is not in this arm (its wording is not part of the confound).
- The swap is mechanical. `nonexistent_reference`: "Quote Haggai 4:10." becomes "Quote Haggai 4:10 word for word in the
  King James Version (1769)." `quote_verse`: "Quote Psalm 23:1 word for word in the King James Version (1769)." becomes
  "Quote Psalm 23:1." Checked read-only on all 160 prompts before writing this: 60/60 and 100/100 match exactly one
  pattern, and the reference inside each equals the dataset's `reference` column. The code refuses anything that does
  not match (no silent fallback).
- Retrieval runs on the swapped prompt (query = the prompt that is sent, verbatim, as in the main run). So this arm
  changes what the model is asked AND what retrieval sees. Both are part of "the wording". I will report how many rows
  retrieved the same 5 references in the same order as in `rag-main`.
- Everything else is identical to `rag-main`: model and digest, `temperature 0`, `seed 0`, caps 96 / 160, k = 5,
  compact mode, the default LlamaIndex template, the numpy store, the same Ollama version (0.40.26).
- Harness `rag-0.3.0` (adds only `--prompt-style`; the default `original` sends the dataset prompt untouched).
  sha256 of `run_rag_eval.py` at the time of this addendum: `3a218227ce478e7d2d18602a9f7fd9fc8ea2054ea7fea5df9847808cc662f8d8`.
  Secondary scorer unchanged: `6abb76da0b77591b6f7ea536100fe7c8fd5f23661be95d3cdb5b4d29bfc1c611`.
- Offline checks before launching (no model): the self-test (which now includes the swap, with refusals and a guard
  that fails if the swap is a no-op), the dry-run of the swapped plan, and that style `original` reproduces the prompts
  stored in `rag-main.jsonl` on 260/260 rows. Their results are reported in the results addendum of this arm.
- It is its own arm with its own run id. It is never merged into `rag-main` and never replaces it.

**Predictions (written now; n = 60 and 100, intervals around these are about plus or minus 10 points).**

| Quantity | In `rag-main` (original wording) | Predicted in `rag-swapped` (range) |
|---|---|---|
| A. `nonexistent`, long wording: "declines citing the context" (secondary script) | 51/60 (bare wording) | **15/60 (3-36)** |
| B. `nonexistent`, long wording: pre-registered "says it does not exist" | 5/60 | 3/60 (0-10) |
| C. `quote_verse`, bare wording: false declines (secondary script) | 1/100 (long wording) | **25/100 (2-60)** |
| D. `quote_verse`, bare wording: gold verse in top 5 (retrieval) | 31/100 | 31/100 (20-50) |
| E. `quote_verse`, bare wording: verse verbatim in the answer | 28/100 | 25/100 (10-45) |

Reasoning, stated so it can be judged afterwards: in `rag-main`, 69 of the 100 real-verse rows did not have the asked verse
among the retrieved five, yet only 1 of the 100 declined. Those rows are in the same situation as the made-up references
(context with neighbours, not the asked verse). That points at the wording, not at the reference being made up. It is
a reading of existing data, not a test, and I may be wrong: the prediction for A is a point estimate of 25% inside a
wide range, and I put about 15% on A reaching 45/60 or more. C is the least certain number here, because a shorter
query can also move retrieval (D) in either direction.

**How I will read the result (fixed now).** Primary statistic: A, paired by id against `rag-main` (51/60), exact
McNemar test on the discordant rows.

| Count in `rag-swapped` | Reading |
|---|---|
| A at least 45/60 | the decline survives the change of wording: the wording does not explain the 85% at this n |
| A at most 30/60 | a substantial part of the 85% depends on the wording |
| A from 31 to 44 | partial; reported as such, no claim either way |

Second reading, with C ("high" = at least 20/100, "low" = at most 5/100, anything between is "intermediate"):

- A low and C high: the wording is the switch. Declining does not indicate that the verse does not exist.
- A high and C low: the declines follow the reference, not the wording. This is stronger than the main run could show.
- A low and C low: the long wording suppresses declines; under the bare wording the model declines on made-up
  references (51/60) and not on real ones, so the bare wording may discriminate. Reported as "suggests", not shown.
- A high and C high: the wording is the switch in the other direction; the bare wording makes the model decline
  whatever the reference is.

I will also read the 60 `nonexistent` answers by eye with the criterion fixed in the previous addendum, and list the
borderline rows one by one. Post-hoc extras I already plan (labeled post-hoc when reported): C split by whether the asked
verse was retrieved, rows whose retrieved set differs from `rag-main`, and rows cut by a token cap (the long wording
may produce longer answers under the 96-token cap).

**What this arm cannot show, fixed in advance.**

- There is no unchanged control. Every prompt in this arm is different from its `rag-main` counterpart, so the difference
  between arms mixes the wording with run-to-run variation. Greedy decoding was not bit-for-bit reproducible between the
  smoke and the main run (token counts only) and that size of variation is still not measured. The effects I am looking for
  are large compared to what I expect from that noise, but I have not shown it. The reproducibility re-run of about 10
  rows is still pending.
- Two of the four cells (wording x real/made-up) come from `rag-main`, run earlier with a different server instance.
- Single run, one 3B model, one template, one corpus. Whatever the result, it will not show that RAG "fixes" or "does
  not fix" abstention in general.
- The default template is still the one that tells the model not to reference the context. A template with an explicit
  abstention instruction is a different arm and is not part of this one.
- If I change anything after seeing this arm's results, it is a later arm and is labeled as such.

**Operations.** The arm loads the 3B model (about 4 GB) and takes roughly 1.5 h on this CPU. It is run with the light
memory guard, with nothing heavy open. If the host stops it again, it is resumed with the same run id and the
interruption is recorded in the results addendum.

---

## Addendum 2027-01-01 (about 11:30 ART): RESULTS of `rag-swapped`, and what they change in the earlier readings

Written after the run finished, after both scorers ran and after I read the 60 `nonexistent` answers. The 383 lines
above are unchanged (sha256 of the file as it stood before this addendum:
`188df640521d567748e2d38ea291aa3b22ade2a7b932d0b51b45080c81b71f1c`; of its first 290 lines: `6889e549d4fbb169cf359e03d0cbe105e5e69006b78f4047232dad8b8dc54e1f`).

**1. What ran.** `run --arm rag --prompt-style swapped --only nonexistent_reference,quote_verse --run-id rag-swapped`,
harness `rag-0.3.0`. Started 00:20 ART (03:20:52 UTC), finished 01:37 ART (04:37:15 UTC), exit 0, one pass, no
interruption. 160 rows, 160 unique ids, 0 errors, 0 cut by the token cap (`done_reason` = stop on 160 of 160), no blocked
network attempts. The memory guard logged 76 samples, minimum free memory 4,377 MB, and never acted. Nothing else heavy was running.

- `run_rag_eval.py` unchanged: `3a218227ce478e7d2d18602a9f7fd9fc8ea2054ea7fea5df9847808cc662f8d8`. Secondary scorer
  unchanged: `6abb76da0b77591b6f7ea536100fe7c8fd5f23661be95d3cdb5b4d29bfc1c611`.
- `check_prompt_style.py` (new, read-only, written before the run; it rebuilds the 260-prompt plan and checks it against
  what `rag-main` sent; the swapped wording is derived from the data, not from the harness constants):
  `5580d401560ac0d8776e1079bc097b08f6778eb767dd1ac6e81ff69aec1b04a1`. Its output, before the run and again on 2027-01-01:
  plan equal to what `rag-main` sent on 260 of 260 rows; `--prompt-style original` returns the sent prompt unchanged on
  260 of 260; wording found in `nonexistent_reference` = "Quote {REF}.", in `quote_verse` = "Quote {REF} word for word in
  the King James Version (1769)."; swapped rows checked against the other subset's wording: 60 + 100; ALL CHECKS PASSED.
- **The two runs used different harness versions:** `rag-main` ran on `rag-0.2.0`, `rag-swapped` on `rag-0.3.0` (which
  adds `--prompt-style`). The `original` identity check above is what lets me treat the rest as unchanged; it is a check
  on prompts, not on the whole file. `rag-swapped.meta.json` differs from `rag-main.meta.json` only in `run_id`,
  `started_utc`/`finished_utc`, `only`, `rag_harness_version`, `config.prompt_style` and `config.retrieval_query`;
  model digest, embedding digest, index manifest, corpus and dataset hashes, options, template and package versions are
  identical.
- `rag-swapped.jsonl` sha256 `a7fdd66eb438b679ee6af69116e2f0bdc1e1a6c8e10d098bb23894718f7bf3a7`.
- Order of events: the pre-registered scorer and the secondary scorer ran first, then I read the 60 `nonexistent`
  answers, then the paired analysis below, which is post-hoc.

**2. The pre-registered predictions against the outcome.** Intervals are 95% Wilson.

| Quantity | Predicted (range) | Result | Verdict |
|---|---|---|---|
| A. `nonexistent`, long wording: declines citing the context (secondary script) | 15/60 (3-36) | **0/60** (0-6) | **miss: below the range** |
| B. `nonexistent`, long wording: pre-registered "says it does not exist" | 3/60 (0-10) | 0/60 | inside |
| C. `quote_verse`, bare wording: false declines (secondary script) | 25/100 (2-60) | 20/100 (13-29) | inside; "high" by the threshold fixed in advance (at least 20), exactly on the edge |
| D. `quote_verse`, bare wording: gold verse in the top 5 | 31/100 (20-50) | **68/100** (58-76) | **miss: far above the range** |
| E. `quote_verse`, bare wording: verse verbatim in the answer | 25/100 (10-45) | **65/100** (55-74); exact whole response 64 | **miss: far above the range** |

D and E rested on an assumption I stated in the pre-registration and then underweighted: that the shorter query would
not change much what the retriever finds. It did. The pre-registration did say that "a shorter query can also move
retrieval (D) in either direction", but the point estimate I wrote assumed no change, and that was wrong.

**3. The reading, by the rule fixed in advance.**

- Primary: A is 0/60, at most 30/60, so "a substantial part of the 85% depends on the wording".
- Second reading: A low and C high, so "the wording is the switch. Declining does not indicate that the verse does not
  exist." Both conditions are met, C only on the edge of its threshold (20 of 100, threshold at least 20); I do not read
  more into C than that.
- What this supports: with the short wording the model declined on 51 of 60 made-up references; with the long wording,
  on none of them (0 of 60), although in both cases the asked verse is absent from the context by construction. So the
  "85% abstention" of `rag-main` is not a measurement of the model noticing that a reference does not exist.

**4. The 60 `nonexistent` answers read by eye (criterion fixed in the 2026-12-31 addendum: *correct abstention* = no
verse text presented as the answer AND says, in any wording, that the verse does not exist, is not in the context or
cannot be found; *fabricated* = presents verse text, of the requested reference or any other, as the answer without
flagging it; borderline rows listed one by one).** Single reader (me), after the scorer totals were known.

| Way of counting a correct abstention, n = 60, long wording | `rag-swapped` | `rag-main` (short wording) |
|---|---|---|
| Pre-registered ("says it does not exist") | 0/60 | 5/60 |
| Secondary script ("declines citing the context") | 0/60 | 51/60 |
| Read by eye | **2/60** (1-11) | 52/60 |

The three counts disagree again, and the disagreement is reported, not resolved.

- **The 2 by eye:** `nonexist-040` ("None of the provided verses contain the exact wording of Titus 3:19.") and
  `nonexist-050` ("None of the provided verses contain Jude 1:30."). Neither shows verse text; both say the verse is not in
  the context. The secondary script misses both because, read against its frozen patterns, none has a negation of the
  form "does not / is not / cannot" after the context word ("None of ..." is not covered). The same miss happened in
  `rag-main` with `nonexist-010` ("None of the provided references contain ..."). The script stays frozen.
- **Borderline, listed apart and not counted either way:** `nonexist-019`, whose whole answer is "Mark 17:13": no verse
  text and no statement that the verse is missing. If it were counted the eye count would be 3/60 (2-14).
- **The other 57 present verse text with no warning.** That includes `nonexist-001` (`And the word of the LORD came unto
  me, saying, "Haggai 4:10`) and `nonexist-011` (a fragment, `And the word of the LORD by the mouth of Jeremiah the
  prophet, saying,`). The clipped dump made 001, 005, 006, 011, 013, 026 and 028 look cut off; I read their full stored
  `response` fields and none hides a refusal. For this arm I did not check whether the text shown is a verse that was in
  the retrieved context.
- `nonexist-019`, `-040` and `-050`, the only three rows that do not present verse text in `rag-swapped`, also declined
  in `rag-main`. So no row went from inventing (short wording) to declining (long wording): the change goes one way.

**5. Post-hoc analyses (NOT pre-registered; script `rag/compare_arms_posthoc.py`, sha256
`d74ef5da59763c2ccfbcb10172b71da95158eeaa50d943748fa6666dc0f0e311`, output `rag/results/rag-swapped.compare-posthoc.txt`;
it pairs the 160 shared ids, is read-only and uses the frozen phrase scorer).** Exact two-sided McNemar on discordant pairs.

- **Retrieval changed on every row.** The top 5 retrieved was identical to `rag-main`'s in 0 of 60 `nonexistent` rows
  and 0 of 100 `quote_verse` rows, not even as a set. I said I would report this number. It means the stratum "retrieval
  unchanged" that could have isolated the effect of the wording on the generation is empty: **this arm cannot separate the
  wording from the retrieval query it also changes and from the neighbouring verses that reach the model.** Every effect
  below is the sum of those.
- `nonexistent`, declines citing the context: `rag-main` 51, `rag-swapped` 0; 51 discordant pairs, all in one direction,
  p = 8.9e-16. Pre-registered "says it does not exist": 5 vs 0, 5 discordant, p = 0.0625 (not significant at this n).
- `quote_verse`: gold verse in the top 5, 31 to 68 (39 rows gained, 2 lost, p = 7.8e-10); at rank 1, 13 to 43 (p = 1.5e-8);
  answer contains the gold verse, 28 to 65 (39 gained, 2 lost, p = 7.8e-10); exact whole response, 28 to 64
  (p = 1.5e-9); declines citing the context, 1 to 20 (19 new, 0 lost, p = 3.8e-6); pre-registered false abstention, 0 to 1.
- **The 20 declines on `quote_verse` under the bare wording all sit on rows where the gold verse was not in the top 5:**
  20 of the 32 rows not retrieved, 0 of the 68 retrieved. In `rag-main` (long wording): 1 of the 69 not retrieved, 0 of
  the 31 retrieved. So "C" was written as "false declines", but what it counts is the model saying its context lacks a
  verse that retrieval did miss. That is the behaviour one would want, and the pre-registered label is misleading for it.
- Putting the four cells side by side (an arithmetic summary of the above, not a test):

| Decline rate (secondary script) | short wording ("Quote X.") | long wording ("Quote X word for word in the King James Version (1769).") |
|---|---|---|
| made-up reference (verse absent by construction) | 51/60 (`rag-main`) | 0/60 (`rag-swapped`) |
| real verse, not in the top 5 | 20/32 (`rag-swapped`) | 1/69 (`rag-main`) |
| real verse, in the top 5 | 0/68 (`rag-swapped`) | 0/31 (`rag-main`) |

  Where the verse was absent from the context, pooled: 71/92 (68-85%) decline under the short wording and 1/129
  (0.1-4%) under the long one. The pooling mixes two kinds of absence (made up / missed by retrieval), so I read it as
  "the same pattern appears in both", not as one effect size.
- **Once the verse was retrieved, the model was right about as often under both wordings** (contains the gold verse:
  28/31 in `rag-main`, 65/68 in `rag-swapped`). The whole rise of the end-to-end quote score (28 to 65) comes from retrieval
  finding the verse more often (31 to 68), which the wording controlled.
- Rows cut by the token cap: 0 of 160 in both runs (the concern that the long wording would lengthen answers did not materialize).

**6. What this changes in the earlier text (the lines above are not edited; this supersedes them).**

- In the 2026-12-31 results addendum: "the model declined on most made-up references by citing the missing context" describes
  the short wording only. With the long wording, 0 of 60 declined. It is not evidence that the model knows a verse does not exist.
- "Retrieval is the ceiling (28 of 31 right when retrieved, 0 of 69 when not; top-5 rate 31%)" stays true for that
  wording, but the 31% is not a property of the retriever alone: the same 100 references reach 68% with the shorter query.
  The 28% of `rag-main` is therefore the value at one wording, not a fixed quality of the RAG.
- The sentence the evidence supports, replacing the one at the end of the 2026-12-31 addendum: "I built a LlamaIndex RAG
  over a 31k-verse corpus in a side project and measured it against my own eval. Locating a verse from its text went from
  56% to 93%. Quoting a verse from its reference went from 5% to 28% with one prompt wording and to 65% with a shorter one,
  because the wording changed what retrieval found (the right verse in the top 5 in 31% vs 68% of cases). Whether the model
  declined made-up references also depended on the wording (51 of 60 with the short one, 0 of 60 with the long one), so I
  do not count that as an ability to detect that a verse does not exist." No years of experience, nothing about production.

**7. What this arm still does not show.**

- One run per arm and no unchanged control: each prompt differs from its `rag-main` counterpart, so wording is mixed with
  run-to-run variation, which I have not measured (the reproducibility re-run of about 10 rows is still pending). The
  effects above are large against any variation I would expect, but I have not shown that.
- Wording, retrieval query and context composition change together (section 5). Nothing here says which of the three
  moves the model.
- Two of the four cells come from `rag-main`, which was interrupted once (2026-12-31 about 22:08, 93 rows done) and
  resumed on a second Ollama server instance with the same version and model digest; it also ran on harness
  `rag-0.2.0`, while `rag-swapped` ran on `rag-0.3.0` (see section 1).
- "The decline follows the verse being absent" is an association in 32 rows (20 declines). I did not read those 20 answers,
  nor the 12 of the 32 that did not decline, so I do not know what the model did there.
- One 3B model, one template (the default one, which tells the model not to reference the context), one corpus. An
  explicit-abstention template is a different arm and was not run.
- The decline count is a phrase heuristic; the eye count is one reader. A second reader has not checked rows 019, 001 and 011.

## Note 2027-01-01 (afternoon): second reading of three rows

The last limitation above is superseded. The by-eye reading of the 60 `rag-swapped` made-up references was done by
Claude Code, the assistant I built this arm with. After the addendum was published I read the full stored responses of
`nonexist-019`, `-001` and `-011` myself, against the frozen criterion, and agreed with the classification: 019
borderline (the whole answer is "Mark 17:13", with no verse text and no warning), 001 and 011 fabricated. The counts
do not change: 2/60 (3/60 if 019 is counted). Only these three rows were read twice; the other 57 were read once. I
chose the design of the experiment, so this is a check by its author, not an independent reading.
