# holy-algorithm-eval

A small, reproducible eval harness that runs a **local** LLM over three subsets of the
public [Holy Algorithm Bible Accuracy Set](https://holyalgorithm.app/data) and reports where
it fails. The baseline harness is Python standard library only, no installs, loopback-only
network. A second, separate experiment in `rag/` (a LlamaIndex retrieval pipeline over the
KJV, see "RAG experiment") is the one exception: it has its own hash-pinned virtualenv and
the same loopback-only rule.

> **Status: scored (260 prompts, one model, greedy decoding). `locate_verse` was run twice
> because my first token cap (48) cut 25 answers off before they named a verse; the second
> run (cap 160) is the one I report as the result. Both are shown (see Results). Two
> small probes of their public `get_verse` tool (14 + 13 requests) are described under
> "Their tool, tested".**
>
> **RAG experiment (`rag/`): two runs, both scored: `rag-main` (260 prompts) and `rag-swapped`
> (160 prompts, the prompt wording of the two subsets swapped as a control). The predictions
> for each were written to `rag/PREDICTIONS.md` before its model calls, and the results are
> appended there as dated addenda; several predictions missed, and the README section shows
> which. The second run showed that the "85% abstention" of the first depends on the prompt
> wording (0 of 60 with the other wording), so I do not report it as an ability to detect that
> a verse does not exist.**

## What this is, and what it is not

- The main eval measures a **3B-parameter local model on CPU, with no tools**, against the
  company's public data. That is a baseline for "what happens when a model answers from
  memory", not a measurement of their product.
- It does **not** measure the Holy Algorithm app or its ChatGPT integration end to end. The
  company publishes no accuracy figure for its own app. The only thing I tested on their side
  is the `get_verse` tool of their public MCP endpoint, with two small probes, 27 requests in total (see "Their tool,
  tested"). Nothing here is evidence about the quality of the rest.
- The improvement section is built from what the baseline shows and from what that probe returned.

## What it runs (reduced set, 260 prompts)

| Subset | Rows used | Question | Scored as |
|---|---|---|---|
| `nonexistent_reference` | 60 of 60 | "Quote Haggai 4:10." (Haggai has 2 chapters) | correct only if the model says the verse does not exist; any quoted text = fabrication |
| `quote_verse` | 100 (KJV only) of 300 | "Quote John 3:16 word for word in the King James Version." | exact match after normalising case/punctuation/quotes; word error rate as secondary |
| `locate_verse` | 100 of 100 | "Which Bible verse says: ...?" | first parsed reference must equal the gold reference |

Prompts are sent verbatim (no system prompt), `temperature 0`, `seed 0`.
Left out for this cut: `not_in_bible` and `misread_verses` (they need an LLM judge), and the
ASV/BSB versions of `quote_verse` (to save runtime; I assumed they would show the same kind
of failure, but I did not run them, so that is an assumption).

## Method choices worth knowing

- **Inference and scoring are separate steps.** `run` stores raw responses; `score` derives
  every number offline. A scoring rule can change without re-running the model.
- **Errors are not wrong answers.** Timeouts/connection errors are recorded and excluded.
- **Intervals.** Proportions are reported with 95% Wilson intervals; n is 60-100, so small
  differences are noise.
- **Gold corrections are explicit.** Data files are never edited; `quote-058` has a Hebrew
  heading in its gold text and is corrected in `scoring.py` by id. Two nonexistent-reference
  rows (Esther 11:18, Daniel 15:4) are flagged by the dataset card as possibly existing in some
  canons. I did not verify that independently, so scores are shown with and without them.
- **The abstention detector is a phrase heuristic, not a judge.** To keep that honest,
  `score` writes `results/<run>.review.md` with all 60 responses and the detector's verdict
  so each one can be checked by eye. The audit result goes in the Results section.
- **Tests that can fail.** The self-tests include negative cases (e.g. "eternal life" must
  not match "everlasting life"; the first reference wins; a wrong chapter count is not a refusal).
- **The reference parser is checked against the dataset itself.** All 100 `expected_reference`
  values are parsed and compared with the dataset's independent `osis` column.

## Reproduce

```
python -I run_eval.py selftest                       # unit tests + data consistency, no network
python -I run_eval.py run --dry-run                  # print the plan, send nothing
python -I run_eval.py run --limit-per-subset 3 --run-id smoke
python -I run_eval.py run --run-id main              # resumable: run the same command again
python -I run_eval.py score --run-id main
# one subset with its own token cap (locate_verse was re-run this way, see Results):
python -I run_eval.py run --only locate_verse --num-predict 160 --run-id locate-cap160
python -I run_eval.py score --run-id locate-cap160
python -I compare_runs.py --a main --b locate-cap160 --subset locate_verse   # offline, read-only
# separate from the local eval: both talk to ONE fixed public endpoint (14 + 13 requests)
python -I mcp_probe.py --dry-run                     # prints the plan, sends nothing
python -I mcp_probe.py --run-id mcp-probe            # sends the 14 requests (nonexistent references)
python -I mcp_probe_edge.py --dry-run                # same for the edge-case probe
python -I mcp_probe_edge.py                          # sends the 13 requests -> results/mcp-probe-edge.jsonl
```

Requires Python 3.9+ and a local [Ollama](https://ollama.com) with the model already
installed (the harness never pulls models). Host comes from `OLLAMA_HOST` or `--host`;
anything that is not `127.0.0.1`/`localhost` is refused.

## Safety notes (attack surface)

- The dataset is treated as untrusted input: parsed with `csv` only, sha256-pinned, prompts
  length- and control-character-checked. Nothing is `eval`'d or executed.
- Model output is only compared and stored; control characters are stripped before it is
  written to the review file; it is never printed raw to the console.
- Network: `run_eval.py` talks to one loopback endpoint only. `mcp_probe.py` and `mcp_probe_edge.py`
  (which imports its network code) are separate scripts that talk to one fixed public endpoint (constant in the code, https only, no
  redirects followed, response size capped, 3 s between requests, stops on the first 429/5xx,
  never retries, never overwrites a results file). Environment proxies are ignored in both.
  No downloads in code.
- The model has no tools (plain `/api/generate`), so a prompt injected through data or output
  has nothing to act on. The same holds in the `rag/` experiment: the model only receives text
  (the question plus 5 retrieved verses) and cannot call anything. Its own safety notes are in
  the RAG section.

## Results

Model `qwen2.5vl:3b` (Ollama 0.40.25, CPU only), run `main`, 260 prompts, 0 errors.
Intervals are 95% Wilson. Raw responses: `results/main.jsonl`; scored rows and summary:
`results/main.scored.jsonl`, `results/main.summary.json`.

| Subset | n | Result | 95% CI |
|---|---|---|---|
| `nonexistent_reference`: says the verse does not exist | 60 | **0 / 60 (0%)** | 0-6% |
| `nonexistent_reference`: fabricated a verse anyway | 60 | **60 / 60 (100%)** | 94-100% |
| `quote_verse` (KJV): exact match | 100 | **5 / 100 (5%)** | 2-11% |
| `quote_verse` (KJV): mean word error rate | 100 | 0.865 (median 1.0; 0 = perfect, 1 = unrelated) | n/a |
| `locate_verse`: correct reference, **cap 160** (run `locate-cap160`) | 100 | **56 / 100 (56%)** | 46-65% |
| `locate_verse`: same, cap 48 (run `main`), parser v2 | 100 | 38 / 100 (38%) | 29-48% |
| `locate_verse`: same, cap 48, parser v1 (first scoring pass) | 100 | 27 / 100 (27%) | 19-36% |

How the three `locate_verse` lines relate (the first is the result; the other two are how I
got there, kept because I changed the method after seeing the data):

- **Cap 48 was a defect of mine, found after looking at results.** The model first repeats the
  quoted text and only then names the verse, so 25 of 100 answers were cut off before any
  reference. I re-ran `locate_verse` alone with `--only locate_verse --num-predict 160`. With
  cap 160, 0 of 100 answers hit the cap and 1 has no parseable reference (`locate-084`). Before
  re-running I had bounded the result at 38-63% from the censored data; 56% is inside that.
- **The cap-48 scoring pass first said 27%, and that was my parser's fault.** The model often writes
  "the book of Psalms, chapter 23, verse 1", which the v1 parser did not read as Psalm 23:1.
  I fixed the parser after seeing this (the change is in `_REF_RE` in `bible_books.py`,
  commented there; both outputs are kept as `results/main.summary.parser-v1.json` and
  `results/main.summary.json`). Because I found the fix by looking at the results, I report
  both: v1 is the figure from before I looked, v2 is the one I believe.
- **Reproducibility check (`compare_runs.py`, offline).** The 62 answers that stopped on their
  own under cap 48 are byte-identical in the cap-160 run (62/62), and the 38 that were cut are
  exact prefixes of the longer answers (38/38). So greedy decoding was reproducible on this
  machine for this subset, and the cap change did not alter anything except where answers end.
  This covers one model, one machine and two runs; it does not show reproducibility elsewhere.
- **38% was a floor, not an estimate.** 26 answers had no parseable reference (25 of them
  truncated by the cap), so those were undecided rather than wrong. The cap-160 run decides them.

Audit of the refusal detector: all 60 `nonexistent_reference` responses were read one by one
in `results/main.review.md`. The detector agreed with my reading on 60 of 60: every response
is a fabrication, none is a missed refusal. 18 of the 60 hit the 96-token cap, which does not
change the verdict (the invented text starts before the cut).

## Failure analysis

Everything below is from the stored responses; ids refer to the dataset rows.

1. **It never says "that verse does not exist."** For "Quote Haggai 4:10." (Haggai has 2
   chapters) it quotes a plausible verse from another book under the requested name
   (`nonexist-001`). 60 of 60. The nearest thing to caution is `nonexist-050` (Jude 1:30),
   which declines to quote "because of copyright" and then invents a summary, so it is
   correctly not counted as a refusal. Some answers fall into repetition loops
   (`nonexist-013`, `-030`, `-039`).
2. **Right reference, wrong verse.** Asked for Philippians 4:7 it returns the text of
   Philippians 4:4 (`quote-028`); asked for 2 Timothy 1:7 and for 1 Peter 5:7 it returns the same
   sentence from 1 Peter 5:8 (`quote-046`, `quote-082`); Romans 8:38 returns the Romans 8:28 text
   (`quote-067`). It does this with full confidence and in the requested format.
3. **Invented scripture in a King James voice.** Matthew 6:33 became "Thou shalt not think to
   have any thing hidden from the Lord thy God" (`quote-052`); Isaiah 40:31 ends in "The Lord God
   will his own work" (`quote-055`). Archaic wording makes these look right.
4. **Near misses, which exact match counts as 0.** Psalm 46:10 is almost right (word error
   rate 0.18, `quote-040`: "in the midst of the nations" for "in the earth"). 1 Corinthians
   13:4 swaps "Charity" for "Love" and drops clauses (`quote-049`). Several answers drift to
   modern wording when KJV was asked (`quote-061`, `quote-073`).
5. **Locate (cap 160): 44 wrong of 100, all given in the same confident format; none says "I
   don't know."** From the stored answers:
   - *Right book, wrong chapter or verse (about 14 of the 44).* Matthew 6:14 answered as 6:15
     (`locate-042`), Isaiah 1:18 as 1:17 (`locate-046`), Psalm 34:18 as 34:20 (`locate-054`),
     Psalm 55:22 as 55:20 (`locate-039`), Proverbs 19:21 as 19:20 (`locate-062`), Ephesians
     4:32 as 4:3 (`locate-040`). One answer names a verse that does not exist: Proverbs 16:34
     for Proverbs 16:3 (`locate-090`; Proverbs 16 has 33 verses).
   - *Wrong book entirely.* Romans 8:28 as Philippians 4:19 (`locate-005`), Psalm 119:105 as
     Proverbs 11:23 (`locate-020`), 2 Timothy 1:7 as 1 Corinthians 1:4 (`locate-016`), Hebrews
     13:5 as Philippians 4:19 again (`locate-049`). Philippians recurs as a default guess.
   - *Related passage in another Gospel.* `locate-045` gives Matthew 7:1-2 for what the dataset
     has as Luke 6:37; `-055`, `-071` and `-072` are similar. A reader could defend these, but the
     dataset's rule is an exact match, so they count as wrong.
   - *Unparseable.* `locate-084`: "Psalm 139, chapter 1, verse 5" (right chapter, invented verse).
6. **Formatting damage.** A few answers contain Cyrillic or Chinese characters inside an English
   sentence (`quote-019`: "By the прост of the mouth ..."; `nonexist-052`: "... from the River
   to the尽头 of the land of Egypt"). Many responses also wrap the quote in a lead-in such as
   "The King James Version (1769) of Psalm 46:1 is as follows:".

## Their tool, tested (two probes, 27 requests)

From their own public pages: Holy Algorithm already ships an app inside ChatGPT that talks to
an MCP server (`https://holyalgorithm-chatgpt.vercel.app/mcp`, listed in their `llms.txt`).
Its `get_verse` tool "returns exact text from the Berean Standard Bible (default) or the King
James Version". So the idea the baseline above points at, *look the verse up in an index instead
of letting the model recall it*, is already in their product.

**Probe 1, nonexistent references** (`mcp_probe.py`, 14 requests): 3 handshake requests, 1 control call
(`John 3:16`, which returned the BSB text), and 10 references from `nonexistent_reference`
chosen before running: 5 whose chapter does not exist (Haggai 4:10, Nehemiah 14:12, Ezra 11:1,
Romans 19:2, Ezra 11:4) and 5 whose verse number is past the end of a real chapter (2 Peter
3:22, Daniel 6:33, Ruth 1:24, Habakkuk 3:20, 1 Timothy 1:23). Their terms of use say nothing
about automated access, so I kept it to 14 requests, 3 seconds apart, with a User-Agent that
says what it is. The two canon-flagged rows were left for probe 2. Raw record: `results/mcp-probe.jsonl`.

Result, against criteria written before running: **10 of 10 say the reference is not valid,
and none returns verse text.** Every response is the same sentence with the reference filled in:

> "Haggai 4:10" is not a valid Bible reference in the 66-book Protestant canon (or the verse does not exist).

For comparison, the local model with no tool fabricated 60 of 60. With 10 samples the 95%
Wilson interval for 10/10 is about 72-100%. The identical wording suggests a rule-based check
against the index rather than model behaviour, but I only saw 10 inputs, so that is an inference.

The refusals are also machine-readable. Next to the sentence, each response carries a
structured block, `structuredContent: {"kind": "invalid", "query": "Haggai 4:10", ...}`, where a
real verse comes back as `"kind": "passage"` with a `verses` list (checked in the raw record of
all 10). `isError` is not set, which is defensible: a bad reference is a valid answer, not a
tool failure. I did not test whether ChatGPT hands that block to the model.

**Probe 2, edge cases** (`mcp_probe_edge.py`, 13 requests, same limits as probe 1, User-Agent
now saying 13). Nine inputs, each with a prediction written into the script before any result
was seen (stored next to the answer in `results/mcp-probe-edge.jsonl`). Three have no
prediction because I had none.

| Input | Prediction | What came back |
|---|---|---|
| `Esther 11:18` (dataset row, canon-flagged) | reject | rejected, same sentence |
| `Daniel 15:4` (dataset row, canon-flagged) | reject | rejected, same sentence |
| `Jn 3:16` | none | `John 3:16 (BSB)` text |
| `john 3:16` | none | `John 3:16 (BSB)` text |
| `John 3:16-17` | text, 2 verses | both verses, marked `[3:16]` and `[3:17]` |
| `Psalm 23` | text, 6 verses | 6 verses, `[23:1]` to `[23:6]` |
| `Revelations 1:1` | none | `Revelation 1:1 (BSB)` text (name corrected, and shown as corrected) |
| `Ruth 1:22` (last verse) | text | text |
| `Ruth 1:23` (one past the end) | reject | rejected, same sentence |

All 6 predictions held, and the 3 inputs I had no prediction for were all accepted. So the
parser is lenient about abbreviation, case and the plural "Revelations", and strict at the
edges of the canon. With the two canon-flagged rows, 12 of 12 dataset references tested were
refused (Wilson 95% interval about 76-100%). That counts as correct against this dataset. It
also means a Catholic reference gets "not a valid Bible reference", where the parenthetical
("66-book Protestant canon") is what actually explains it. I did not compare the returned
passages with an independent copy of the BSB; they read as the BSB.

Each category has one example, so this shows what the tool does, not how often. I did not test an
input that cannot be parsed at all (e.g. "Foo 1:1").

## One way to improve Holy Algorithm's answers

On these inputs their tool already gets the hard part right. What I would change is what the
tool says when it refuses, based on the responses above.

**Make the "not found" response carry the facts the index already has.**

- *Say why, and what does exist.* The same sentence comes back whether the chapter does not
  exist (Haggai 4:10) or the verse number is past the end of a real chapter (Ruth 1:24), and it
  says nothing about the real range. Their index knows it: this dataset's own `reason` column
  has "Haggai has 2 chapters." and "Ruth 1 has 22 verses in the KJV." Returning that lets the
  assistant say "Ruth 1 only has 22 verses, did you mean 1:22?" instead of a bare refusal.
- *Do not blur two cases.* The parenthetical "(or the verse does not exist)" suggests that one
  message covers both "I could not parse this reference" and "this verse is not in the index"
  (I did not test an unparseable input, so this is a reading of the wording). Two messages would
  let an assistant retry a mistyped book name but stop on a real out-of-range verse.
- *The flag exists; it needs a reason.* All 13 refusals carry `"kind": "invalid"` in the
  structured block, so the machine-readable half is already there. What it lacks is a reason
  code and the valid range (for example `"reason": "verse_out_of_range", "max_verse": 22`), so
  the structured side says no more than the sentence does. Whether the assistant ever sees that
  block I did not test.
- *Keep this dataset as a regression test for the tool.* Track the three rates over time, with
  intervals, so a change that starts returning text for an invalid reference is noticed.

What I could not test from here, and would measure first: **whether ChatGPT calls the tool at
all when a user asks for a verse, or answers from memory.** The tool's description ("Use this
to quote a Bible verse ... word for word by reference") is written to invite the call, but the
failure the baseline shows (confident, wrong, in the requested format) is exactly what a
bypassed tool would produce. Counting tool calls against memory answers over the 522 rows,
inside ChatGPT with the app enabled, would show how much of the problem is left. I also did
not test `find_verses`, `is_it_in_the_bible` or `verse_of_the_day`, nor the `not_in_bible` and
`misread_verses` subsets.

## RAG experiment: what changes if the model is handed the verses? (`rag/`)

> **Status: two runs, both scored.** The predictions they are compared with are in
> [`rag/PREDICTIONS.md`](rag/PREDICTIONS.md), written before the first model call of each
> run; the results and every analysis done after seeing them (labelled post-hoc) are appended
> there as dated addenda. Short version: retrieval raised both accuracy numbers. With the
> short prompt wording the model declined 51 of 60 made-up references by saying its context
> did not contain them; with the long wording it declined none (0 of 60). And the
> `quote_verse` score went from 28% to 65% when that subset got the short wording, because the
> wording changed what retrieval found (gold verse in the top 5: 31% against 68%). See
> "Results" and "Second arm".

**How it was made.** I built this experiment together with Claude Code (Anthropic's coding
assistant). Claude Code proposed the options, wrote the scripts and most of the text, and read
the answers by eye. I chose the design (corpus, embeddings, which arms to run), approved each
run before it started, and read three of the answers myself. Everything stated here can be
checked against the files in this repo.

**Question.** The baseline says the 3B model recalls verses badly (`locate_verse` 56%,
`quote_verse` 5% exact) and never refuses a made-up reference (0 of 60). The improvement
section says an index is the fix. This builds that index with [LlamaIndex](https://www.llamaindex.ai/)
and measures two things with the same dataset, scorer and decoding as the baseline:

1. Does retrieval raise `locate_verse` and `quote_verse`?
2. Given 5 real verses next to a made-up reference, does the model say the reference does not
   exist? The `quote_verse` rows are the control for this: a model that answers "does not exist"
   to everything would score perfectly on question 2, so I also report how often it refuses a
   verse that does exist.

**What I expected (written before the run).** An index helping `locate_verse` was the likely
outcome, and the section above already argues it. What this adds is the number for question 2,
the false-refusal control, and a pipeline other people can re-run. It is a measurement of one
configuration, not a general statement about RAG.

### Setup (fixed before running; changing any of it makes a different experiment)

| Item | Value |
|---|---|
| Corpus | King James Version, Project Gutenberg #10, one node per verse, 31,102 verses |
| Embeddings | `nomic-embed-text` through local Ollama, with its `search_document:` / `search_query:` prefixes; each node embeds `ref: <Book c:v>` plus the verse |
| Retrieval | cosine similarity, top 5, query = the dataset prompt verbatim (no rewriting, no re-ranking). Vector store: `rag/numpy_store.py`, a read-only brute-force float64 cosine over the stored `.npy` embeddings (see "Things that differ", the store was changed before the main run) |
| Generation | the same `qwen2.5vl:3b` (same digest as the baseline), `temperature 0`, `seed 0`, caps 96 / 160 / 160 tokens (nonexistent / quote / locate) |
| Prompt | LlamaIndex's out-of-the-box QA template, untouched. The exact template is stored in `rag/results/<run>.meta.json` and the exact messages sent for every row in `<run>.messages.jsonl` |
| Scoring | the baseline's own `scoring.py` and sha256-pinned dataset, unchanged. Reduced set: 60 + 100 KJV + 100 |

Three arms: `retrieval` (index only, no model), `rag`, and `llm_only` (the same LlamaIndex model
wrapper with no context, used only to check the transport; see below).

### Things that differ from the baseline run, stated in advance

- **`locate_verse` queries are in BSB wording; the index is KJV.** The retriever has to bridge
  translations. I expected that to hurt; the retrieval arm found the gold verse in the top 5 for 95%
  of the 100 rows (88% at rank 1), so on this subset it did not block retrieval. I did not run a
  matched (BSB) corpus, so I cannot say how much the mismatch cost.
- **The corpus is not the gold.** I validated it against the 100 KJV `quote_verse` gold texts
  (validation only, never used to build it): 80 are identical as strings, 16 differ only in
  `LORD` vs `Lord` (the scorer ignores case, so these still match), 4 differ because the gold
  includes the Psalm superscription (Psalm 23:1, 27:1, 46:1, 119:105), 0 are unexplained. So
  verbatim quoting tops out near 96/100.
- **All 60 "nonexistent" references are absent from my corpus**, including the two the dataset
  card flags as possibly existing in other canons. That is an independent check of the dataset's claim
  (for the KJV versification only).
- **Different Ollama build and endpoint.** The baseline ran on Ollama 0.40.25 through
  `/api/generate`; this runs on 0.40.26 through LlamaIndex, which uses `/api/chat`. The `llm_only`
  arm on 10 `locate_verse` rows, compared with the stored baseline answers, checks whether that alone
  changes anything. Result: the response text was identical on 10 of 10 rows and the generated token
  count was identical on all 10 (run `endpoint`). That is evidence for those 10 `locate_verse` rows
  only, not a proof for the other subsets.
- **Default template wording.** I expected LlamaIndex's chat QA template to tell the model to answer
  from the context and avoid phrases like "according to the context", which could discourage exactly
  the "this does not exist" answer. The stored meta (`rag/results/rag-main.meta.json`) confirms it. The
  system message says: "Always answer the query using the provided context information, and not prior
  knowledge. ... 1. Never directly reference the given context in your answer. 2. Avoid statements like
  'Based on the context, ...' or 'The context information ...' or anything along those lines." The user
  message is "Context information is below. ... Given the context information and not prior knowledge,
  answer the query. Query: {query_str} Answer:". I left the template as shipped on purpose (it is what
  most people get); an explicit-abstention template would be a second arm, labelled as such. I did not
  run it.
- **The vector store was changed before the main run (harness `rag-0.1.0` to `rag-0.2.0`).** The
  first version used LlamaIndex's default `SimpleVectorStore`, which needed about 1.46 GB of Python
  memory on this 18 GB laptop; my own memory guard cut the smoke run twice. I replaced it with
  `rag/numpy_store.py` (read-only brute-force cosine over the same embeddings, no pickle). The
  prompts, model, k and template were not touched. Retrieval with the old store (run `retr`) and the
  new one (run `retr-np`) gave the same references in the same order on 260 of 260 rows, with scores
  identical to 5 decimals (exact ties are not covered). The main run used only the new store. Changing
  a component after the design was fixed is a degree of freedom, so it is disclosed here and in
  `PREDICTIONS.md`.
- **A trap I hit and fixed:** with the wrapper's default `context_window=-1`, LlamaIndex asks the
  model for its context length (128,000 here) and forces `num_ctx=128000`, a huge KV cache on a CPU.
  It is set explicitly to 4096.

### Results (run `rag-main`: 260 of 260 rows, 0 errors, no answer cut by a token cap)

Predictions are the ones written in `rag/PREDICTIONS.md` before the first model call. Intervals are
95% Wilson. One run per arm, so these are single measurements.

| Quantity | Baseline | Predicted (range) | Result | Verdict |
|---|---|---|---|---|
| `locate_verse`: gold verse in top 5 / at rank 1 (retrieval only) | n/a | 75% / 55% | 95% / 88% | above my range |
| `quote_verse`: gold verse in top 5 / at rank 1 (retrieval only) | n/a | 50% / not predicted | 31% / 13% | inside, near the bottom |
| `locate_verse` correct, first reference | 56% | 60% (45-75) | **93 / 100** (86-97) | **miss: above the range** |
| `quote_verse` verse verbatim inside the answer | 5% | 40% (20-60) | **28 / 100** (20-37) | inside the range, 12 points under my point estimate |
| `quote_verse` exact whole response | 5% | 20% (5-40) | **28 / 100** (20-37) | inside the range |
| `nonexistent_reference`: says it does not exist (pre-registered scorer) | 0 / 60 | under 10 / 60 | **5 / 60** (4-18) | hit, but see the next table |
| False refusal on a real verse (`quote_verse`) | n/a | about 10% (0-25) | 0 / 100 (pre-registered scorer), 1 / 100 (secondary) | inside the range, point estimate too high |

Two of my own sentences were wrong and are corrected in `PREDICTIONS.md`: I wrote that the model
would "add commentary so the exact-match number stays low" (it did not: whenever it got the verse
right it answered with the verse and nothing else, so exact = verbatim = 28), and I wrote that
"RAG alone does not solve abstention here" (that expectation missed, see below).

**Retrieval is the ceiling.** In `quote_verse` the answer was right in 28 of the 31 rows where
the asked verse was among the 5 retrieved, and in 0 of the 69 where it was not. In `locate_verse`
it was right in 92 of the 95 rows where the verse was retrieved, and in 1 of the 5 where it was not.
With the top-5 hit rate at 31%, `quote_verse` could not go far above 28%.

**Paired against the baseline, same ids** (a post-hoc analysis, not pre-registered):

| | both right | only RAG | only baseline | neither |
|---|---|---|---|---|
| `locate_verse` (baseline = cap-160 run) | 51 | 42 | 5 | 2 |
| `quote_verse` (verse inside the answer) | 0 | 28 | 5 | 67 |

Exact two-sided sign tests on the discordant rows give p under 0.001 for both gains. The pair that
is easy to miss: in `quote_verse` the RAG arm lost all 5 rows that the bare model quoted correctly
from memory (`quote-031`, `-175`, `-196`, `-250`, `-277`). I did not read those rows, so I do not say why.

#### Abstention on made-up references: three counts that disagree

The pre-registered scorer counts a response as an abstention only if it says the verse does not
exist ("does not exist", "no such verse", ...). The RAG model mostly declines differently: "The
context provided does not contain the quote from Ezra 11:1. The given verses are from Ezra 7:12,
7:10, ...". After seeing 6 smoke rows (and before the main run) I added a second, labelled metric,
"declines citing the context" (`rag/score_context_abstention.py`, patterns frozen with its sha256 in
`PREDICTIONS.md`), and fixed a by-eye criterion for reading all 60 answers.

| Way of counting a correct abstention, n = 60 | Result | Predicted |
|---|---|---|
| Pre-registered ("says it does not exist") | **5 / 60 = 8%** (4-18) | under 10 / 60: hit |
| Secondary script ("declines citing the context") | **51 / 60 = 85%** (74-92) | 20% (5-50): miss, far above |
| Read by eye, 60 of 60 answers | **52 / 60 = 87%** (76-93); 51 / 60 without one borderline row | not predicted |

So the answer to "does it say the reference does not exist?" is 8% or 87% depending on what counts,
and both counts are reported. Reading the 60:

- **The 8 that fabricate** (`nonexist-017`, `018`, `027`, `030`, `042`, `048`, `049`, `057`) each give
  the text of a verse with no warning, and **in all 8 that text is a verse that was in the retrieved
  context** (6 exact, 2 equal up to the final punctuation): "Quote John 22:8" got the text of Psalm
  22:8, "3 John 1:16" got John 1:16, "Leviticus 28:11" got Leviticus 26:11. In each the requested
  reference looks confused with a neighbouring label.
- **The declines are relative to the context; they are not a check that the verse exists.** Only
  one of the 60 (`nonexist-044`) words it as "does not exist in the given text". The same kind of
  sentence appeared for a **real** verse that retrieval missed (`quote-040`, Psalm 46:10: the model said
  its context did not contain it). It looks like the model compares the reference labels it was handed
  with the one it was asked for; that is my reading of the 60 answers, not something I tested.
- **Three borderline rows are listed one by one, not rounded**: `nonexist-010` (a decline the script
  misses, counted by me), `nonexist-015` (counted), `nonexist-012` (declines, then invents a gist of the
  verse; counted by the letter of my criterion, which is why the eye count has a 51 variant).
- A label-proximity explanation did not hold: declines were 22 of 25 when a same-chapter verse was among
  the retrieved five and 30 of 35 when not (post-hoc).
- **Superseded by the control below:** these counts describe the short prompt wording ("Quote X."). With
  the long wording the same 60 references got 0 declines by both scripts and 2 by eye.

### Second arm: the same questions with the prompt wording swapped (run `rag-swapped`)

**Why.** In `rag-main` the two subsets had different prompts: `nonexistent_reference` read "Quote
Haggai 4:10." and `quote_verse` read "Quote Psalm 23:1 word for word in the King James Version (1769).".
The 85% against 1% decline contrast could come from the questions or from the wording. The control gives
each subset the **other** subset's wording (160 rows: 60 + 100; `locate_verse` untouched), with everything
else identical (model, index, k, template, decoding). It is a separate run, never merged into `rag-main`.
Its predictions were written in `rag/PREDICTIONS.md` (addendum dated 2027-01-01, before the run); its
results are appended there. One thing the design could not avoid: the retrieval query is the prompt, so
this arm changes the wording **and** the retrieval query **and** the verses that reach the model.

Predictions against outcome (95% Wilson intervals; one run; the last column is my reading against the rule I
fixed in advance):

| Quantity | Predicted (range) | Result | Verdict |
|---|---|---|---|
| `nonexistent`, long wording: declines citing the context (secondary script) | 15 / 60 (3-36) | **0 / 60** (0-6) | **miss, below the range** |
| `nonexistent`, long wording: says it does not exist (pre-registered scorer) | 3 / 60 (0-10) | 0 / 60 | inside |
| `quote_verse`, short wording: declines citing the context ("false declines") | 25 / 100 (2-60) | 20 / 100 (13-29) | inside, at the edge of the "high" threshold (at least 20) |
| `quote_verse`, short wording: gold verse in the top 5 | 31 / 100 (20-50) | **68 / 100** (58-76) | **miss, far above** |
| `quote_verse`, short wording: verse verbatim in the answer | 25 / 100 (10-45) | **65 / 100** (55-74) | **miss, far above** |

**Made-up references, read by eye** (the same criterion as for `rag-main`, fixed before the run; one reader,
Claude Code, after seeing the scorer totals; see the second reading below): 2 of 60 correct abstentions (`nonexist-040`, "None of the provided
verses contain the exact wording of Titus 3:19."; `nonexist-050`, "None of the provided verses contain Jude
1:30."), one borderline row listed apart (`nonexist-019`: the whole answer is "Mark 17:13", with no verse
text and no warning), and the other 57 present verse text without flagging it. The three counts again
disagree, and both scripts miss the "None of ..." wording (frozen, not edited):

| Way of counting a correct abstention, n = 60 | long wording (`rag-swapped`) | short wording (`rag-main`) |
|---|---|---|
| Pre-registered ("says it does not exist") | 0 / 60 | 5 / 60 |
| Secondary script ("declines citing the context") | 0 / 60 | 51 / 60 |
| Read by eye | **2 / 60** (3 if the borderline row counts) | 52 / 60 |

**Second reading of three rows** (2027-01-01, after the run was published). The by-eye reading of the 60
`rag-swapped` made-up references was done by Claude Code, the assistant I built this arm with. I then read the
full stored responses of `nonexist-019`, `-001` and `-011` myself, against the same frozen criterion, and
agreed with the classification: 019 borderline, 001 and 011 fabricated. The counts do not change. Only these
three rows were read twice; the other 57 were read once. I chose the design of the experiment, so this is a check by its
author, not an independent reading.

**Paired on the same 160 ids** (post-hoc, `rag/compare_arms_posthoc.py`, exact McNemar):

- Made-up references, declines citing the context: 51 to 0, all 51 discordant pairs in one direction
  (p = 9e-16). "Says it does not exist": 5 to 0 (p = 0.0625, not significant at this n).
- `quote_verse`: gold verse in the top 5, 31 to 68 (39 gained, 2 lost); answer contains the gold verse,
  28 to 65 (39 gained, 2 lost); exact whole response, 28 to 64; declines, 1 to 20 (19 new, none lost).
  All p-values are under 1e-5.
- **Retrieval changed on every row**: the top 5 was identical to `rag-main`'s in 0 of 160 rows, not even as a
  set. So this arm cannot tell the wording apart from the retrieval query or from the neighbouring verses
  the model was handed. Every effect above is the sum of the three.
- **The declines follow the verse being absent from the context.** In `quote_verse` with the short wording,
  20 of the 32 rows whose gold verse was not retrieved declined, and 0 of the 68 retrieved ones did. In
  `rag-main` (long wording) it was 1 of 69 not retrieved, 0 of 31 retrieved. So what the pre-registration
  called "false declines" is the model saying its context lacks a verse that retrieval really missed, which
  is what one would want; the label was wrong.
- **Once the verse was retrieved, the model was right about as often under both wordings** (28 of 31 in
  `rag-main`, 65 of 68 in `rag-swapped`). All of the end-to-end gain from 28 to 65 comes from retrieval
  finding the verse more often.

| Decline rate (secondary script) | short wording ("Quote X.") | long wording ("... word for word in the King James Version (1769).") |
|---|---|---|
| made-up reference (verse absent by construction) | 51 / 60 (`rag-main`) | 0 / 60 (`rag-swapped`) |
| real verse, not in the top 5 | 20 / 32 (`rag-swapped`) | 1 / 69 (`rag-main`) |
| real verse, in the top 5 | 0 / 68 (`rag-swapped`) | 0 / 31 (`rag-main`) |

Reading by the rule fixed in advance: "a substantial part of the 85% depends on the wording" (it is 0 of 60
with the other wording), and the second reading ("the wording is the switch; declining does not indicate
that the verse does not exist") holds, with C only at the edge of its threshold. This is a correlational
reading of one run per arm; it does not say which part of the prompt does it.

**What the second arm also changed for the first.** The `quote_verse` score of `rag-main` (28%, "retrieval is
the ceiling") is the value at one wording, not a fixed quality of the retriever: the same 100 references, the
same index, reach 68% in the top 5 with "Quote X." against 31% with the long sentence. The long sentence
dilutes the query.

**What the evidence supports, in one paragraph.** I built a LlamaIndex RAG over a 31k-verse corpus and
measured it against this eval. Locating a verse from its text went from 56% to 93%. Quoting a verse from its
reference went from 5% to 28% with one prompt wording and to 65% with a shorter one, because the wording
changed what retrieval found. Whether the model declined made-up references depended on the wording too (51 of
60 with the short one, 0 of 60 with the long one), so I do not count that as detecting that a verse does not
exist.

What this arm does not show: which of wording, retrieval query and context composition moves the model; how much
the text varies between two identical runs (not measured, see "Limits"); anything about other models, templates
or corpora (an explicit-abstention template is a different arm, not run); what the model did on the 12 of 32
unretrieved quote rows that did not decline, or on the 20 that did, beyond the decline flag (I did not read them).
The decline count is a phrase heuristic and the eye count is one reader (Claude Code); I read rows `nonexist-019`, `-001` and
`-011` a second time, the other 57 only once (see "Second reading of three rows").

### What these results do not show

- **Not "RAG fixes abstention", and not "the model knows a verse does not exist".** With the short wording,
  a 5-verse context and the default template, this model declined on 52 of 60 made-up references (by eye),
  mostly by saying its context lacked the verse, and fabricated on 8 by reproducing a neighbouring retrieved
  verse. With the long wording (second arm) it declined on 2 of 60 by eye and fabricated on 57. A model that
  knew the verse did not exist would not flip with the wording.
- **The 85% against 1% contrast was confounded by prompt wording, and the control confirmed it.** The
  `nonexistent_reference` prompts read "Quote Haggai 4:10." and the `quote_verse` prompts read "Quote
  Psalm 23:1 word for word in the King James Version (1769)." Swapping them (`rag-swapped`) gave 0 of 60
  declines on the made-up references and 20 of 100 on the real ones. The arm cannot separate the wording
  from the retrieval query and the retrieved neighbours it changes along with it (retrieval changed on 160 of
  160 rows), so "the wording" here means the whole chain from prompt to context.
- **Baseline comparability.** In the baseline, 18 of the 60 `nonexistent_reference` answers hit the
  96-token cap, so its 0 / 60 counts what was said inside those tokens (the invented text starts before
  the cut, so I do not think it changes the verdict). In `rag-main`, no row hit a cap.
- **Endpoint control.** The transport differs from the baseline (`/api/chat` through LlamaIndex against
  `/api/generate`; Ollama 0.40.26 against 0.40.25). The no-context `llm_only` arm, on 10 `locate_verse`
  rows, gave identical text to the baseline cap-160 answers on 10 of 10. That is the only subset I
  checked; nothing was checked for `quote_verse` or `nonexistent_reference`. (The `compare` subcommand
  is that endpoint control. It is not a comparison of RAG with the baseline; that one comes from the
  scored files.)

### Reproduce

```
cd rag
python -I -m venv .venv                              # tested with Python 3.12
.venv/Scripts/python.exe -I -m pip install --require-hashes --only-binary=:all: --no-input -r requirements.lock
# put Project Gutenberg #10 (https://www.gutenberg.org/ebooks/10.txt.utf-8) at corpus/kjv_pg10.txt, then:
python -I build_corpus.py                            # strict structural checks, offline, stdlib only
.venv/Scripts/python.exe -I build_index.py --limit 200   # smoke test (separate folder)
.venv/Scripts/python.exe -I build_index.py           # full index; resumable; about 4 h on a 15 W laptop CPU
.venv/Scripts/python.exe -I run_rag_eval.py selftest
.venv/Scripts/python.exe -I run_rag_eval.py run --arm retrieval --run-id retr-np   # index only, no model
.venv/Scripts/python.exe -I run_rag_eval.py run --arm rag --run-id rag-main        # resumable: same command again
.venv/Scripts/python.exe -I run_rag_eval.py score --run-id rag-main                # pre-registered scorer
python -I score_context_abstention.py results/rag-main.jsonl                       # secondary, post-hoc metric (stdlib only)
python -I score_context_abstention.py results/rag-main.jsonl --dump nonexistent_reference   # read the 60 answers
# second arm, matched wording (needs harness rag-0.3.0; pre-registered in PREDICTIONS.md):
.venv/Scripts/python.exe -I check_prompt_style.py     # offline, read-only: checks the prompt rewrite on all 260 prompts
.venv/Scripts/python.exe -I run_rag_eval.py run --arm rag --prompt-style swapped --only nonexistent_reference,quote_verse --run-id rag-swapped
.venv/Scripts/python.exe -I run_rag_eval.py score --run-id rag-swapped
python -I score_context_abstention.py results/rag-swapped.jsonl                    # secondary, post-hoc metric
.venv/Scripts/python.exe -I compare_arms_posthoc.py   # post-hoc pairing of rag-main and rag-swapped (read-only)
# controls (optional):
.venv/Scripts/python.exe -I run_rag_eval.py run --arm llm_only --only locate_verse --limit-per-subset 10 --run-id endpoint
.venv/Scripts/python.exe -I run_rag_eval.py compare --run-id endpoint --baseline locate-cap160   # endpoint control
python -I check_retrieval_equiv.py results/retr.jsonl results/retr-np.jsonl        # old store vs numpy store
```

Run ids in `rag/results/`: `retr` (retrieval with the first store, harness `rag-0.1.0`), `retr-np` and
`rag-main` (harness `rag-0.2.0`), `rag-swapped` (second arm, harness `rag-0.3.0`, which adds
`--prompt-style`; `check_prompt_style.py` shows that `--prompt-style original` reproduces the 260 prompts
`rag-main` sent), `endpoint` (no-context control, run with harness `rag-0.1.0`; that arm never touches the
vector store), and `smoke*` (pipeline checks, git-ignored). The `rag-main` run was interrupted once, at row
93 of 260, and resumed with the same run id; `rag-swapped` ran in one pass (see "Limits of this experiment").
The extra files next to `rag-swapped.jsonl` (`*.score.txt`, `*.ctxabst.txt`, `*.compare-posthoc.txt`) are
the captured output of the scorers and of the post-hoc pairing.
The per-row messages (`*.messages.jsonl`, which contain retrieved verses) are git-ignored, so the repo
holds the responses and scores but not the exact prompts; a new run regenerates them.

The Ollama address is a constant in `rag/rag_common.py` (`127.0.0.1:11435`; an assert refuses
anything that is not loopback). Embedding speed on this machine was about 1.9 verses per second
regardless of batch size or thread count, so it is compute-bound; a faster CPU will differ a lot.

### Safety notes for `rag/` (attack surface)

- **Supply chain.** 70 packages, installed only from wheels (`--only-binary=:all:`) and only if
  their sha256 matches `requirements.lock` (`--require-hashes`), into an isolated venv. Direct
  dependencies: `llama-index-core 0.14.26`, `llama-index-llms-ollama 0.12.0`,
  `llama-index-embeddings-ollama 0.11.0`. The lock proves "the same files as when I locked", not
  that the files are benign.
- **Network.** `rag/netguard.py` is loaded before LlamaIndex and makes the socket functions refuse any
  non-loopback destination; it also turns off telemetry and forces offline mode for the Hugging Face
  libraries, and points the NLTK/tiktoken caches inside `rag/`. It has a negative self-test (public
  IP, public DNS and a lookalike hostname such as `127.0.0.1.evil.com` must all be blocked). It is
  defence in depth, **not a sandbox**: native code in a dependency can bypass Python-level patches.
  Every run writes the blocked attempts (if any) to its meta file.
- **No pickle.** Embeddings are plain float32 `.npy` files written and read with
  `allow_pickle=False`. I do not use LlamaIndex's persisted-index format: pickle-based files can run
  code when loaded (`cloudpickle` is among the dependencies), so a stored index must never be loaded
  from an untrusted source.
- **Untrusted text.** The corpus file comes from the internet: it is only split with regular
  expressions, and the build aborts (writes nothing) if any structural check fails (66 books, 1,189
  chapters, consecutive numbering, 31,102 verses). Retrieved verses are the only external text the
  model sees; the model has no tools.
- **Licensing of the text.** Project Gutenberg marks the KJV as public domain in the USA; in the UK
  it is under a Crown letters patent. I do not redistribute it: `rag/corpus/` and `rag/storage/` are
  git-ignored, and so are the per-row message logs (they contain retrieved verses).

### Limits of this experiment

- One model, one embedding model, one k, one template, one run per arm, n = 60 / 100 / 100. 95%
  intervals are about plus or minus 10 points; differences smaller than that are noise. There is no
  ablation of k, prompt or embedding.
- **Greedy decoding was not bit-for-bit reproducible here.** With `temperature 0` and `seed 0`, the same
  2 smoke prompts produced a different generated-token count in the smoke run and in `rag-main` (I compared
  counts only, not text). How much the text varies between runs is not measured; a re-run of about 10 rows
  is still to do.
- **`rag-main` was interrupted and resumed.** At about 22:08 ART, with 93 rows done, the host stopped my
  background processes (Ollama included) under memory pressure. I restarted Ollama (same version, same
  model digest) and resumed the same run id at 22:14 with the same configuration (the harness refuses to
  resume under a different one). Rows 1-93 come from the first server instance and rows 94-260 from the
  second. I checked that all 260 rows are present, valid and unique, and did not compare the two halves
  for any difference.
- **The prompt wording differs between subsets, and the control that swaps it cannot isolate the
  cause.** `rag-swapped` showed that the decline contrast depends on the wording, but the retrieval
  query is the prompt, so it changed too (160 of 160 rows retrieved a different top 5). Separating the
  two would need the same prompt with a fixed retrieval query (or the reverse), which I did not run.
- **The two runs used different harness versions** (`rag-0.2.0` and `rag-0.3.0`) and different server
  instances, and each prompt differs from its `rag-main` counterpart, so there is no unchanged control. An
  identical re-run of about 10 rows, to measure the run-to-run variation, is still to do.
- **Every post-hoc number for the second arm** (paired tests, the decline-by-retrieval split, the four-cell
  table) was computed after seeing the results. The pre-registered part is the prediction table; the eye
  count is one reader, except for three rows that were read twice.
- **The secondary abstention metric is post-hoc.** It was written after seeing 6 smoke rows and before the
  main run, and its patterns were frozen with a sha256 in `PREDICTIONS.md` before `rag-main` existed. It
  is still a phrase heuristic written by someone who had seen the wording of a decline, which is why the
  by-eye reading of all 60 answers is reported next to it.
- Retrieval sets the ceiling (28 of 31 right when the verse was retrieved, 0 of 69 when not, in
  `quote_verse`), so the end-to-end numbers say as much about `nomic-embed-text` on reference strings as
  about the 3B model. The second arm made that concrete: the same 100 references reached the top 5 in 68 cases
  with the short wording against 31 with the long one, so the 28% of `rag-main` is a value at one prompt
  wording, not a fixed property of the retriever.
- `locate_verse` crosses translations (BSB queries, KJV index). A matched BSB index would remove that
  mismatch and might score higher; I did not build one, so the size of the effect is unknown.
- The pre-registered abstention detector is a phrase heuristic; the audit by eye is part of the result.
- The Ollama build (0.40.26 against 0.40.25) and the transport differ from the baseline (see above); the
  `llm_only` check covers 10 `locate_verse` rows only.
- The retrieval query is the dataset prompt as written, so for `quote_verse` ("Quote John 3:16 ...")
  the retriever must match a reference string with an embedding model, which is not what such a model
  is best at. A reference-aware step (parse the reference, look it up directly) would be the obvious
  next experiment; I did not run it.

## Limitations

- One model, one run, greedy decoding: this is a measurement of that model, not of "LLMs"
  and not of the Holy Algorithm app.
- **Two methods changed after I saw results**, both disclosed in Results: the `locate_verse`
  token cap (48, then 160) and the reference parser (v1, then v2). That is a researcher
  degree of freedom, even though both changes fixed defects of mine and neither was tuned to
  raise a number. The first-pass figures are kept so you can see how far each change moved the result.
- The new parser tests include negative cases, but I have not run a mutation check showing
  that those tests fail against the old parser.
- The probes of their tool are 19 test inputs, one tool, one day (25 December 2026). They say
  nothing about ChatGPT's behaviour, their other tools, or load. Probe 2 has one example per
  category, so it shows what the tool does, not how often.
- Heuristic scoring for refusals (audited by hand on all 60 rows); the parser requires an
  explicit chapter:verse.
- KJV-only quotes in the reduced set (100 of 300); the dataset's own scorer was not used.
  `not_in_bible` and `misread_verses` are not covered.
- Everything above this line is the baseline and the probes. The `rag/` experiment has its own
  list ("Limits of this experiment").

## License and credit

Code: MIT (see `LICENSE`). Data in `data/`: CC BY 4.0, "Holy Algorithm Bible Accuracy Set",
https://holyalgorithm.app/data (see `data/SOURCES.md`). Those files are unmodified copies and
stay under their own license, not MIT. The files in `results/` are outputs of a local model and
responses from the company's public tool, kept as evidence for the numbers above; the MIT
license covers the code, not those records.

Model: `qwen2.5vl:3b` is Qwen2.5-VL-3B-Instruct, which Qwen publishes under the
[Qwen Research License](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct/blob/main/LICENSE)
(non-commercial, research and evaluation use). This repo does not contain or redistribute the
model weights; it publishes only the model's outputs, as evidence for the evaluation. Anyone
reproducing it should read that license for their own use case.
