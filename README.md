# holy-algorithm-eval

A small, reproducible eval harness that runs a **local** LLM over three subsets of the
public [Holy Algorithm Bible Accuracy Set](https://holyalgorithm.app/data) and reports where
it fails. Python standard library only, no installs, loopback-only network.

> **Status: scored (260 prompts, one model, greedy decoding). `locate_verse` was run twice
> because my first token cap (48) cut 25 answers off before they named a verse; the second
> run (cap 160) is the one I report as the result. Both are shown (see Results). Two
> small probes of their public `get_verse` tool (14 + 13 requests) are described under
> "Their tool, tested".**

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
  has nothing to act on.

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
