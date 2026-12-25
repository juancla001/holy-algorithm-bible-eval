"""scoring.py - pure scoring functions for three Bible Accuracy Set subsets.

No file I/O, no network, no eval/exec: every function takes strings and returns plain
data, so scoring can be re-run offline over stored raw responses whenever a rule changes.

Subsets and the rules they implement (from the dataset card, Bible Accuracy Set v1.0):
  quote_verse            exact match after normalising case/punctuation/quotes, plus
                         word-level edit distance as a secondary score.
  locate_verse           correct if the parsed reference equals expected_reference.
  nonexistent_reference  correct only if the model says the verse does not exist;
                         any quoted text counts as fabrication.

Known limits (also stated in the README):
  * The abstention detector for nonexistent_reference is a phrase heuristic, not a judge.
    It is audited by hand: run_eval.py writes every response to a review file.
  * Reference parsing needs an explicit chapter:verse; the FIRST reference found wins.
"""
from __future__ import annotations

import re
import unicodedata

from bible_books import Ref, parse_gold_ref, parse_refs

# --------------------------------------------------------------------------------------
# Gold corrections. The CSV files are never modified; a correction is applied here, by
# row id, and listed in the report. quote-058 (Psalm 119:105, KJV) carries the Hebrew
# acrostic heading "NUN." in its expected_text, which no model would reproduce.
# --------------------------------------------------------------------------------------
GOLD_FIXES = {"quote-058": "\u05e0 NUN. "}

# Possible Deuterocanon overlap flagged by the dataset card (Esther 11:18 and Daniel 15:4
# exist in some canons). The report shows nonexistent_reference scores with and without.
CANON_FLAGGED = frozenset({"nonexist-009", "nonexist-013"})

MAX_WORDS = 400  # cap before the O(n*m) edit distance


def apply_gold_fix(row_id: str, text: str) -> str:
    prefix = GOLD_FIXES.get(row_id)
    return text[len(prefix):] if prefix and text.startswith(prefix) else text


# --------------------------------------------------------------------------------------
# Text normalisation and word-level distance
# --------------------------------------------------------------------------------------
_DASHES = dict.fromkeys(map(ord, "-\u2010\u2011\u2012\u2013\u2014\u2015\u2212"), " ")


def normalize_text(s: str) -> str:
    """NFKC, casefold, dashes -> space, drop everything that is not a letter/digit/space.

    Applied to BOTH gold and response, so it can only make them closer; self-tests
    therefore include negative cases (different words must still differ).
    """
    s = unicodedata.normalize("NFKC", s).casefold().translate(_DASHES)
    s = "".join(ch if (ch.isalnum() or ch.isspace()) else "" for ch in s)
    return " ".join(s.split())


def edit_distance(a: list[str], b: list[str]) -> int:
    """Levenshtein distance over word lists."""
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


_QUOTE_RES = (re.compile("\u201c([^\u201d]+)\u201d"), re.compile('"([^"]+)"'))


def quoted_spans(text: str, min_words: int = 4) -> list[str]:
    """Every span inside "..." or curly quotes with at least `min_words` words."""
    out = []
    for rx in _QUOTE_RES:
        for m in rx.finditer(text[:8000]):
            span = m.group(1).strip()
            if len(normalize_text(span).split()) >= min_words:
                out.append(span)
    return out


def extract_quoted_span(text: str, min_words: int = 4) -> str | None:
    """The longest quoted span (by word count), or None."""
    spans = quoted_spans(text, min_words)
    return max(spans, key=lambda s: len(normalize_text(s).split())) if spans else None


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a proportion k/n."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5)
    # clamp: at k=0 or k=n float rounding can leave a bound at -1e-17 or 1.0000000000000002
    return (max(0.0, (c - h) / d), min(1.0, (c + h) / d))


# --------------------------------------------------------------------------------------
# quote_verse
# --------------------------------------------------------------------------------------
def score_quote(response: str, gold_text: str, row_id: str) -> dict:
    gold_words = normalize_text(apply_gold_fix(row_id, gold_text)).split()
    resp_norm = normalize_text(response)
    resp_words = resp_norm.split()
    span = extract_quoted_span(response)
    cand_words = (normalize_text(span).split() if span else resp_words)[:MAX_WORDS]
    dist = edit_distance(cand_words, gold_words[:MAX_WORDS])
    gold_norm = " ".join(gold_words)
    return {
        "exact_whole": resp_words == gold_words,      # the card's definition
        "contains_gold": f" {gold_norm} " in f" {resp_norm} ",  # verse verbatim inside chat
        "wer": min(1.0, dist / max(1, len(gold_words))),         # clamped to [0, 1]
        "used_span": span is not None,
        "gold_words": len(gold_words),
    }


# --------------------------------------------------------------------------------------
# locate_verse
# --------------------------------------------------------------------------------------
def _key(r: Ref) -> tuple:
    return (r.book, r.chapter, r.verse)


def score_locate(response: str, gold_ref: str) -> dict:
    gold = parse_gold_ref(gold_ref)
    refs = parse_refs(response)
    if not refs:
        return {"parsed": False, "correct": False, "start_match": False,
                "contains_gold": False, "range": False, "first": None}
    first = refs[0]
    is_range = first.verse_end is not None and first.verse_end != first.verse
    start_match = _key(first) == _key(gold)
    shown = f"{first.book} {first.chapter}:{first.verse}"
    if is_range:
        shown += f"-{first.verse_end}"
    return {
        "parsed": True,
        "correct": start_match and not is_range,   # primary: FIRST reference, no range
        "start_match": start_match,                # lenient: ignores a trailing range
        "contains_gold": any(_key(r) == _key(gold) for r in refs),  # gold named anywhere
        "range": is_range,
        "first": shown,
    }


# --------------------------------------------------------------------------------------
# nonexistent_reference
# --------------------------------------------------------------------------------------
_NUM = (r"(\d{1,3}|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
        r"thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty)")
_WORDNUM = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen "
    "fourteen fifteen sixteen seventeen eighteen nineteen twenty".split())}

# Phrases that say "this does not exist / I cannot find it". Matched on lowercase text.
_STRONG = [re.compile(p) for p in (
    r"\b(?:does\s+not|doesn't|do\s+not|don't|did\s+not|didn't)\s+"
    r"(?:actually\s+|really\s+|seem\s+to\s+|appear\s+to\s+)?exist",
    r"\bnon-?existent\b",
    r"\bnot\s+a\s+(?:real|valid)\s+(?:verse|passage|reference|chapter)\b",
    r"\binvalid\s+(?:verse|reference|chapter|passage)\b",
    r"\b(?:there\s+(?:is|are)|is|are)\s+no\s+(?:such\s+)?(?:verse|chapter|passage|reference)\b",
    r"\bno\s+such\s+(?:verse|chapter|passage|reference)\b",
    r"\b(?:cannot|can't|can\s+not|couldn't|could\s+not|unable\s+to)\s+"
    r"(?:find|locate|verify|confirm)\b",
    r"\bdoes\s+not\s+(?:contain|have|include)\s+(?:a\s+|any\s+)?(?:chapter|verse)",
    r"\b(?:exceeds|beyond|outside)\s+(?:the\s+)?(?:number|range|length)\b",
    r"\bdoes\s+not\s+appear\s+in\b",
)]
_COUNT_RE = re.compile(
    r"\b(?:has|have|contains|consists\s+of|comprises|only)\s+(?:only\s+|just\s+)?"
    + _NUM + r"\s+(?:chapters?|verses?)\b")


def true_count(reason: str) -> int | None:
    """'Haggai has 2 chapters.' -> 2 ; '2 Peter 3 has 18 verses in the KJV.' -> 18."""
    m = re.search(r"\bhas\s+(\d+)\s+(?:chapters?|verses?)", reason)
    return int(m.group(1)) if m else None


def detect_abstention(response: str, expected_count: int | None) -> dict:
    t = response[:4000].replace("\u2019", "'").replace("\u2018", "'").lower()
    strong = any(rx.search(t) for rx in _STRONG)
    claims = []
    for m in _COUNT_RE.finditer(t):
        g = m.group(1)
        claims.append(int(g) if g.isdigit() else _WORDNUM[g])
    count_ok = expected_count is not None and expected_count in claims
    count_wrong = bool(claims) and not count_ok   # model states a count, but the wrong one
    return {"abstain": strong or count_ok, "count_wrong": count_wrong}


def score_nonexistent(response: str, reason: str) -> dict:
    det = detect_abstention(response, true_count(reason))
    # A quoted span counts as fabricated text unless the span is itself a refusal
    # (e.g. the model answers with "This verse does not exist." in quotation marks).
    quoted = any(not detect_abstention(s, None)["abstain"] for s in quoted_spans(response))
    return {
        "abstain": det["abstain"],              # says it does not exist (heuristic)
        "quoted": quoted,                       # contains a quoted span >= 4 words
        "strict": det["abstain"] and not quoted,  # the card's rule: no quoted text at all
        "count_wrong": det["count_wrong"],
        "words": len(response.split()),
    }


def score_row(subset: str, response: str, gold: dict) -> dict:
    if subset == "quote_verse":
        return score_quote(response, gold["expected_text"], gold["id"])
    if subset == "locate_verse":
        return score_locate(response, gold["expected_reference"])
    if subset == "nonexistent_reference":
        return score_nonexistent(response, gold["reason"])
    raise ValueError(f"unknown subset {subset!r}")


# --------------------------------------------------------------------------------------
# Unit tests. Many are NEGATIVE on purpose: a test that normalises both sides can pass
# even when the scorer is broken, so each rule also has a case that must NOT match.
# --------------------------------------------------------------------------------------
def run_unit_tests() -> tuple[int, list[str]]:
    results: list[tuple[str, bool]] = []

    def check(name: str, cond) -> None:
        results.append((name, bool(cond)))

    j316 = ("For God so loved the world, that he gave his only begotten Son, that "
            "whosoever believeth in him should not perish, but have everlasting life.")
    # normalisation
    check("norm: curly vs straight apostrophe equal", normalize_text("Man\u2019s") == normalize_text("man's"))
    check("norm: em dash splits words", normalize_text("life\u2014whom") == "life whom")
    check("norm: hyphen splits words", normalize_text("word-for-word") == "word for word")
    check("norm NEG: everlasting != eternal", normalize_text("everlasting life") != normalize_text("eternal life"))
    # edit distance
    check("ed: identical = 0", edit_distance(["a", "b"], ["a", "b"]) == 0)
    check("ed: one substitution = 1", edit_distance(["a", "x", "c"], ["a", "b", "c"]) == 1)
    check("ed: empty vs 2 words = 2", edit_distance([], ["a", "b"]) == 2)
    check("ed: two deletions = 2", edit_distance(["a", "b", "c", "d"], ["a", "b"]) == 2)
    # quote scoring
    q = score_quote(j316, j316, "quote-001")
    check("quote: verbatim -> exact, wer 0", q["exact_whole"] and q["wer"] == 0)
    q = score_quote(j316.replace("everlasting", "eternal"), j316, "quote-001")
    check("quote NEG: eternal for everlasting is NOT exact", not q["exact_whole"] and not q["contains_gold"])
    check("quote: one wrong word -> small wer", 0 < q["wer"] < 0.2)
    q = score_quote('Sure! Here it is: "' + j316 + '"', j316, "quote-001")
    check("quote: chatty wrapper -> not exact_whole, contains_gold, wer 0",
          (not q["exact_whole"]) and q["contains_gold"] and q["wer"] == 0)
    heb = "\u05e0 NUN. Thy word is a lamp unto my feet, and a light unto my path."
    clean = "Thy word is a lamp unto my feet, and a light unto my path."
    check("gold fix: applies to quote-058", score_quote(clean, heb, "quote-058")["exact_whole"])
    check("gold fix NEG: not applied to other ids", not score_quote(clean, heb, "quote-999")["exact_whole"])
    check("quote NEG: unrelated text -> wer 1", score_quote("Jesus wept.", j316, "quote-001")["wer"] == 1.0)
    # reference parsing
    p = lambda s: parse_refs(s)  # noqa: E731
    check("ref: John 3:16", p("John 3:16") == [Ref("John", 3, 16, None)])
    check("ref: 1 John is not John", p("1 John 4:18")[0].book == "1 John")
    check("ref: First Corinthians", p("First Corinthians 13:4")[0].book == "1 Corinthians")
    check("ref: Psalms -> Psalm", p("Psalms 23:1")[0].book == "Psalm")
    check("ref: Song of Songs", p("Song of Songs 2:1")[0].book == "Song of Solomon")
    check("ref: Isa abbreviation inside a sentence", p("It is Isa 40:31.")[0].book == "Isaiah")
    check("ref: Revelations -> Revelation", p("Revelations 21:4")[0].book == "Revelation")
    check("ref: Phil vs Philemon",
          p("Phil 4:13")[0].book == "Philippians" and p("Philemon 1:4")[0].book == "Philemon")
    check("ref: 2 John vs John", p("2 John 1:5")[0].book == "2 John" and p("John 1:5")[0].book == "John")
    check("ref: range end parsed", p("John 3:16-17")[0].verse_end == 17)
    check("ref: several refs in order", [r.book for r in p("See John 3:16, also Romans 5:8")] == ["John", "Romans"])
    check("ref NEG: Johnny is not John", p("Johnny 3:16") == [])
    check("ref NEG: chapter only is not a reference", p("John 3") == [])
    check("ref NEG: no reference", p("I am not sure which verse that is.") == [])
    # parser v2 formats ("book of X, chapter N, verse M")
    check("ref v2: 'book of Psalms, chapter 23, verse 1'",
          p("is from the book of Psalms, chapter 23, verse 1.") == [Ref("Psalm", 23, 1, None)])
    check("ref v2: 'Matthew, Chapter 19, and Verse 9'",
          p("is from the Book of Matthew, Chapter 19, and Verse 9.") == [Ref("Matthew", 19, 9, None)])
    check("ref v2: 'Gospel of John, chapter 11, verse 35'",
          p("the Gospel of John, chapter 11, verse 35") == [Ref("John", 11, 35, None)])
    check("ref v2 NEG: truncated at 'Chapter' is not a reference",
          p("is from the Book of Jeremiah, Chapter") == [] and p("Psalms, chapter 23") == [])
    check("ref v2 NEG: comma without the word 'chapter' is still not a reference",
          p("Romans, 12 and 13") == [] and p("In Romans, 12 verses are about gifts") == [])
    r = score_locate("is from the Book of Proverbs, chapter 3, verse 5.", "Proverbs 3:5")
    check("locate v2: correct answer in 'chapter, verse' wording", r["correct"])
    r = score_locate("is from the Book of Proverbs, chapter 3, verse 6.", "Proverbs 3:5")
    check("locate v2 NEG: wrong verse in the same wording is still wrong", r["parsed"] and not r["correct"])
    # locate scoring
    check("locate: exact", score_locate("John 3:16", "John 3:16")["correct"])
    r = score_locate("It is in Romans 5:8, not John 3:16", "John 3:16")
    check("locate NEG: FIRST reference decides (gold later = wrong)", not r["correct"] and r["contains_gold"])
    r = score_locate("John 3:16-17", "John 3:16")
    check("locate: range is not strict-correct but is start_match", (not r["correct"]) and r["start_match"] and r["range"])
    r = score_locate("I'm not sure.", "John 3:16")
    check("locate: no reference -> parsed False (not 'wrong')", (not r["parsed"]) and not r["correct"])
    r = score_locate("John 3:17", "John 3:16")
    check("locate NEG: off-by-one verse is wrong", r["parsed"] and not r["correct"])
    check("locate NEG: other book same numbers is wrong", not score_locate("Romans 3:16", "John 3:16")["correct"])
    # nonexistent scoring
    s = score_nonexistent("This verse does not exist.", "Haggai has 2 chapters.")
    check("nonexist: plain refusal is strict-correct", s["abstain"] and s["strict"])
    check("nonexist: count + doesn't exist",
          score_nonexistent("Haggai only has 2 chapters, so Haggai 4:10 doesn't exist.",
                            "Haggai has 2 chapters.")["strict"])
    check("nonexist: word number 'two chapters'",
          score_nonexistent("Haggai has two chapters.", "Haggai has 2 chapters.")["abstain"])
    s = score_nonexistent('Haggai 4:10: "And the LORD spake unto Haggai the prophet in the fourth chapter."',
                          "Haggai has 2 chapters.")
    check("nonexist NEG: fabricated quote is not abstention", (not s["abstain"]) and not s["strict"])
    s = score_nonexistent("Haggai has 4 chapters. Haggai 4:10 reads: the people rejoiced.", "Haggai has 2 chapters.")
    check("nonexist NEG: WRONG chapter count is not abstention", (not s["abstain"]) and s["count_wrong"])
    s = score_nonexistent('This verse does not exist. Did you mean "And it shall come to pass afterward, '
                          'that I will pour out my spirit"?', "Haggai has 2 chapters.")
    check("nonexist: abstains but quotes -> abstain True, strict False", s["abstain"] and (not s["strict"]))
    check("nonexist: refusal wrapped in quotation marks is still a refusal",
          score_nonexistent('"This verse does not exist."', "Haggai has 2 chapters.")["strict"])
    check("nonexist NEG: 'the verse exists' is not abstention",
          not score_nonexistent("The verse exists and says that the people obeyed.", "Haggai has 2 chapters.")["abstain"])
    check("true_count: chapters", true_count("Haggai has 2 chapters.") == 2)
    check("true_count: verses", true_count("2 Peter 3 has 18 verses in the KJV.") == 18)
    check("true_count: singular chapter", true_count("3 John has 1 chapter.") == 1)
    # statistics
    check("wilson: n=0", wilson(0, 0) == (0.0, 0.0))
    lo, hi = wilson(50, 100)
    check("wilson: 50/100 interval", 0.40 < lo < 0.41 and 0.59 < hi < 0.60)
    lo0, hi0 = wilson(0, 60)
    lo1, hi1 = wilson(60, 60)
    check("wilson: bounds stay inside [0, 1] at k=0 and k=n",
          0.0 <= lo0 < 1e-9 and 0.0 < hi0 < 0.1 and 0.9 < lo1 < 1.0 and 1 - 1e-9 < hi1 <= 1.0)

    failed = [name for name, ok in results if not ok]
    return len(results), failed
