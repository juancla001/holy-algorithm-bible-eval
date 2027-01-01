"""build_corpus.py: turn Project Gutenberg #10 (King James Version) into one JSON object per verse.

Standard library only. Offline: reads corpus/kjv_pg10.txt, writes corpus/kjv_verses.jsonl and
corpus/kjv_verses.meta.json. It never opens a socket and never executes anything it reads.

The input is untrusted text (downloaded from the internet), so it is only split and matched
with regular expressions. The build is STRICT: if any structural check fails, nothing is
written and the exit code is 1. A silently wrong corpus would make every later number
meaningless.

Checks (each one can fail the build):
  1. exactly 66 book headings in the body, in canonical order (spelling cross-checked against ../bible_books.py);
  2. each heading contains its book's name (and the ordinal for 1/2/3 John, Samuel, ...);
  3. every verse token N:N is consecutive: chapter n+1 starts at verse 1, no gaps, no repeats;
  4. chapters per book match the standard 66-book list (1189 in total).

Run (from the rag folder):  python -I build_corpus.py
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # `python -I` does not add the script dir; reuse the eval's book table
import bible_books  # noqa: E402  (canonical names, canon order, 66 entries)

SRC = HERE / "corpus" / "kjv_pg10.txt"
OUT = HERE / "corpus" / "kjv_verses.jsonl"
META = HERE / "corpus" / "kjv_verses.meta.json"
SOURCE_URL = "https://www.gutenberg.org/ebooks/10.txt.utf-8"

# Standard chapter counts of the 66-book Protestant canon, canon order (sum = 1189).
EXPECTED_CHAPTERS = [
    50, 40, 27, 36, 34, 24, 21, 4, 31, 24, 22, 25, 29, 36, 10, 13, 10, 42, 150, 31, 12, 8, 66, 52, 5, 48,
    12, 14, 3, 9, 1, 4, 7, 3, 3, 3, 2, 14, 4,                                  # Old Testament (39)
    28, 16, 24, 21, 28, 16, 16, 13, 6, 6, 4, 4, 5, 3, 6, 4, 3, 1, 13, 5, 5, 3, 5, 1, 1, 1, 22,  # NT (27)
]
EXPECTED_VERSES_TOTAL = 31102  # commonly cited KJV total; reported, and a mismatch is flagged

# Canonical order, spelled like the dataset ("Psalm", "Song of Solomon"). NOTE: bible_books.BOOK_NAMES
# is NOT in canon order (it registers unnumbered books first, so index 8 is Ezra, not 1 Samuel),
# so the order lives here and BOOK_NAMES is only used as a spelling cross-check (same set of names).
CANON = [
    "Genesis", "Exodus", "Leviticus", "Numbers", "Deuteronomy", "Joshua", "Judges", "Ruth",
    "1 Samuel", "2 Samuel", "1 Kings", "2 Kings", "1 Chronicles", "2 Chronicles", "Ezra", "Nehemiah",
    "Esther", "Job", "Psalm", "Proverbs", "Ecclesiastes", "Song of Solomon", "Isaiah", "Jeremiah",
    "Lamentations", "Ezekiel", "Daniel", "Hosea", "Joel", "Amos", "Obadiah", "Jonah", "Micah", "Nahum",
    "Habakkuk", "Zephaniah", "Haggai", "Zechariah", "Malachi",
    "Matthew", "Mark", "Luke", "John", "Acts", "Romans", "1 Corinthians", "2 Corinthians", "Galatians",
    "Ephesians", "Philippians", "Colossians", "1 Thessalonians", "2 Thessalonians", "1 Timothy",
    "2 Timothy", "Titus", "Philemon", "Hebrews", "James", "1 Peter", "2 Peter", "1 John", "2 John",
    "3 John", "Jude", "Revelation",
]

# This Gutenberg edition keeps the classic titles: Samuel is "The First/Second Book of the Kings
# (Otherwise Called: The First Book of Samuel)" and 1-2 Kings are the "Third/Fourth Book of the Kings".
HEADING_OVERRIDE = {
    "1 Samuel": ("first", "book of the kings"),
    "2 Samuel": ("second", "book of the kings"),
    "1 Kings": ("third", "book of the kings"),
    "2 Kings": ("fourth", "book of the kings"),
    "Ecclesiastes": ("preacher",),  # Gutenberg's heading line before 1:1 is "The Preacher"
}

ORDINALS = {"1": "first", "2": "second", "3": "third"}
START_RE = re.compile(r"^\*\*\* START OF (THE|THIS) PROJECT GUTENBERG EBOOK")
END_RE = re.compile(r"^\*\*\* END OF (THE|THIS) PROJECT GUTENBERG EBOOK")
VERSE_START_RE = re.compile(r"^1:1\s")
# The testament title lines sit between books in the body and must not leak into a verse.
TESTAMENT_RE = re.compile(r"^The (Old|New) Testament of the King James Version of the Bible$")
TOKEN_RE = re.compile(r"(?<!\d)(\d{1,3}):(\d{1,3})(?=\s|$)")


def fail(msg: str) -> None:
    print(f"BUILD FAILED: {msg}", file=sys.stderr)
    sys.exit(1)


def heading_matches(name: str, heading: str) -> bool:
    """True if a Gutenberg heading plausibly belongs to canonical book `name`."""
    h = heading.lower()
    if name in HEADING_OVERRIDE:
        return all(part in h for part in HEADING_OVERRIDE[name])
    parts = name.split(" ", 1)
    if parts[0] in ORDINALS:  # "1 Samuel" -> needs "samuel" and "first"
        return parts[1].lower() in h and ORDINALS[parts[0]] in h
    return name.lower() in h


def main() -> None:
    if not SRC.is_file():
        fail(f"missing input {SRC}")
    raw_bytes = SRC.read_bytes()
    raw = raw_bytes.decode("utf-8-sig", errors="strict")
    lines = raw.splitlines()

    # --- 1. cut the licence boilerplate off both ends --------------------------------------
    start = next((i for i, l in enumerate(lines) if START_RE.match(l)), None)
    end = next((i for i, l in enumerate(lines) if END_RE.match(l)), None)
    if start is None or end is None or end <= start:
        fail("START/END markers not found")
    body = lines[start + 1:end]

    # --- 2. book headings = a non-empty line whose next non-empty line starts with "1:1" ----
    nonempty = [(i, l.strip()) for i, l in enumerate(body) if l.strip()]
    headings = []  # (index in body, text)
    for k in range(len(nonempty) - 1):
        if VERSE_START_RE.match(nonempty[k + 1][1] + " ") and not TOKEN_RE.match(nonempty[k][1]):
            headings.append(nonempty[k])
    if len(headings) != 66:
        fail(f"expected 66 book headings, found {len(headings)}")
    names = CANON
    if len(CANON) != 66 or set(CANON) != set(bible_books.BOOK_NAMES):
        fail("CANON spelling differs from bible_books.BOOK_NAMES: "
             f"{sorted(set(CANON) ^ set(bible_books.BOOK_NAMES))}")
    for (idx, text), name in zip(headings, names):
        if not heading_matches(name, text):
            fail(f"heading {text!r} does not match canonical book {name!r} (order or text changed)")

    # --- 3. split every book into verses by scanning N:N tokens -----------------------------
    records, anomalies = [], []
    chapters_per_book = []
    bounds = [h[0] for h in headings] + [len(body)]
    for b, name in enumerate(names):
        block_lines = [l.strip() for l in body[bounds[b] + 1:bounds[b + 1]] if l.strip()]
        block_lines = [l for l in block_lines if not TESTAMENT_RE.match(l)]
        block = " ".join(block_lines)
        toks = list(TOKEN_RE.finditer(block))
        if not toks:
            fail(f"no verse tokens in {name}")
        prev_c, prev_v = 0, 0
        for t, m in enumerate(toks):
            c, v = int(m.group(1)), int(m.group(2))
            if c == prev_c:
                ok = v == prev_v + 1
            else:
                ok = c == prev_c + 1 and v == 1
            if not ok:
                anomalies.append(f"{name}: after {prev_c}:{prev_v} came {c}:{v}")
            prev_c, prev_v = c, v
            seg_end = toks[t + 1].start() if t + 1 < len(toks) else len(block)
            text = re.sub(r"\s+", " ", block[m.end():seg_end]).strip()
            if not text:
                anomalies.append(f"{name} {c}:{v}: empty text")
            records.append({"book": name, "chapter": c, "verse": v,
                            "ref": f"{name} {c}:{v}", "text": text})
        chapters_per_book.append(prev_c)

    if anomalies:
        print(f"{len(anomalies)} structural anomalies, first 12:", file=sys.stderr)
        for a in anomalies[:12]:
            print("  ", a, file=sys.stderr)
        fail("verse numbering is not consecutive; nothing written")

    # --- 4. chapter counts against the standard list ----------------------------------------
    bad = [(n, got, exp) for n, got, exp in zip(names, chapters_per_book, EXPECTED_CHAPTERS) if got != exp]
    if bad:
        fail(f"chapter count differs from the standard canon: {bad[:8]}")
    if sum(chapters_per_book) != 1189:
        fail(f"chapters total {sum(chapters_per_book)} != 1189")

    # --- 5. write (only reached when every check passed) ------------------------------------
    with OUT.open("w", encoding="utf-8", newline="\n") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    out_sha = hashlib.sha256(OUT.read_bytes()).hexdigest()
    meta = {
        "source": "Project Gutenberg eBook #10, The King James Version of the Bible",
        "source_url": SOURCE_URL,
        "rights_as_stated_by_source": "Public domain in the USA.",
        "input_sha256": hashlib.sha256(raw_bytes).hexdigest(),
        "output_sha256": out_sha,
        "verses": len(records),
        "expected_verses_total": EXPECTED_VERSES_TOTAL,
        "verses_match_expected_total": len(records) == EXPECTED_VERSES_TOTAL,
        "chapters": sum(chapters_per_book),
        "built_on": date.today().isoformat(),
    }
    META.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    print(f"OK  books={len(names)}  chapters={sum(chapters_per_book)}  verses={len(records)}"
          f"  (expected total {EXPECTED_VERSES_TOTAL}: {'match' if len(records) == EXPECTED_VERSES_TOTAL else 'DIFFERENT'})")
    print(f"input  sha256 {meta['input_sha256']}")
    print(f"output sha256 {out_sha}")
    for ref in ("Genesis 1:1", "Psalm 23:1", "John 3:16", "Ruth 1:22", "Revelation 22:21"):
        hit = next((r for r in records if r["ref"] == ref), None)
        print(f"  {ref}: {hit['text'][:90] if hit else 'MISSING'}")


if __name__ == "__main__":
    main()
