"""bible_books.py - 66-book Protestant canon, alias table and reference parser.

Why this exists: the locate_verse subset is scored by comparing the book/chapter/verse
the model names against the gold reference. Models write references in many shapes
("1 John 4:18", "First John 4:18", "I Jn 4:18", "Psalms 23:1"), so a parser with an
explicit alias table is needed. The dataset card suggests an external package; this
module replaces it so the harness stays stdlib-only (nothing to install, nothing to audit).

Canonical names follow the dataset's own spelling ("Psalm", "Song of Solomon",
"1 Corinthians"), and OSIS ids follow its `osis` column, so selftest can cross-check
this table against the dataset independently.

Attack surface: input is untrusted text (model output). It is length-capped before
matching, the regex is a flat alternation of literals (no nested quantifiers), and
nothing is evaluated or executed.
"""
from __future__ import annotations

import re
from collections import namedtuple

Ref = namedtuple("Ref", "book chapter verse verse_end")

# (canonical name, OSIS id, lowercase aliases). Aliases must be unique across books;
# ambiguous abbreviations ("jud", "ph", "is", "am", "ez") are deliberately left out
# because a false positive (wrong book) is worse than a miss (reported as "unparsed").
_SINGLE = [
    ("Genesis", "Gen", ["genesis", "gen", "gn"]),
    ("Exodus", "Exod", ["exodus", "exod", "exo", "ex"]),
    ("Leviticus", "Lev", ["leviticus", "lev", "lv"]),
    ("Numbers", "Num", ["numbers", "num", "nm"]),
    ("Deuteronomy", "Deut", ["deuteronomy", "deut", "dt"]),
    ("Joshua", "Josh", ["joshua", "josh", "jos"]),
    ("Judges", "Judg", ["judges", "judg", "jdg"]),
    ("Ruth", "Ruth", ["ruth"]),
    ("Ezra", "Ezra", ["ezra", "ezr"]),
    ("Nehemiah", "Neh", ["nehemiah", "neh"]),
    ("Esther", "Esth", ["esther", "esth"]),
    ("Job", "Job", ["job"]),
    ("Psalm", "Ps", ["psalm", "psalms", "ps", "psa", "pss"]),
    ("Proverbs", "Prov", ["proverbs", "prov", "prv"]),
    ("Ecclesiastes", "Eccl", ["ecclesiastes", "eccl", "eccles", "ecc"]),
    ("Song of Solomon", "Song",
     ["song of solomon", "song of songs", "songs of solomon", "song", "sos"]),
    ("Isaiah", "Isa", ["isaiah", "isa"]),
    ("Jeremiah", "Jer", ["jeremiah", "jer"]),
    ("Lamentations", "Lam", ["lamentations", "lam"]),
    ("Ezekiel", "Ezek", ["ezekiel", "ezek", "eze"]),
    ("Daniel", "Dan", ["daniel", "dan"]),
    ("Hosea", "Hos", ["hosea", "hos"]),
    ("Joel", "Joel", ["joel"]),
    ("Amos", "Amos", ["amos"]),
    ("Obadiah", "Obad", ["obadiah", "obad"]),
    ("Jonah", "Jonah", ["jonah", "jon"]),
    ("Micah", "Mic", ["micah", "mic"]),
    ("Nahum", "Nah", ["nahum", "nah"]),
    ("Habakkuk", "Hab", ["habakkuk", "hab"]),
    ("Zephaniah", "Zeph", ["zephaniah", "zeph", "zep"]),
    ("Haggai", "Hag", ["haggai", "hag"]),
    ("Zechariah", "Zech", ["zechariah", "zech", "zec"]),
    ("Malachi", "Mal", ["malachi", "mal"]),
    ("Matthew", "Matt", ["matthew", "matt", "mat", "mt"]),
    ("Mark", "Mark", ["mark", "mrk", "mk"]),
    ("Luke", "Luke", ["luke", "luk", "lk"]),
    ("John", "John", ["john", "jhn", "jn"]),
    ("Acts", "Acts", ["acts", "act"]),
    ("Romans", "Rom", ["romans", "rom"]),
    ("Galatians", "Gal", ["galatians", "gal"]),
    ("Ephesians", "Eph", ["ephesians", "eph", "ephes"]),
    ("Philippians", "Phil", ["philippians", "phil", "php"]),
    ("Colossians", "Col", ["colossians", "col"]),
    ("Titus", "Titus", ["titus", "tit"]),
    ("Philemon", "Phlm", ["philemon", "philem", "phlm", "phm"]),
    ("Hebrews", "Heb", ["hebrews", "heb"]),
    ("James", "Jas", ["james", "jas"]),
    ("Jude", "Jude", ["jude"]),
    ("Revelation", "Rev", ["revelation", "revelations", "revelation of john", "rev"]),
]

# Numbered books: (numbers, base name, OSIS base, base aliases).
_NUMBERED = [
    ((1, 2), "Samuel", "Sam", ["samuel", "sam", "sm"]),
    ((1, 2), "Kings", "Kgs", ["kings", "kgs", "ki"]),
    ((1, 2), "Chronicles", "Chr", ["chronicles", "chron", "chr"]),
    ((1, 2), "Corinthians", "Cor", ["corinthians", "cor"]),
    ((1, 2), "Thessalonians", "Thess", ["thessalonians", "thess", "thes"]),
    ((1, 2), "Timothy", "Tim", ["timothy", "tim"]),
    ((1, 2), "Peter", "Pet", ["peter", "pet"]),
    ((1, 2, 3), "John", "John", ["john", "jn", "jhn"]),
]
# "1 John", "1John", "I John", "First John", "1st John" (and the 2/3 equivalents).
_PREFIXES = {
    1: ["1 ", "1", "i ", "first ", "1st "],
    2: ["2 ", "2", "ii ", "second ", "2nd "],
    3: ["3 ", "3", "iii ", "third ", "3rd "],
}

_ALIAS: dict[str, str] = {}         # lowercase alias -> canonical name
OSIS_TO_BOOK: dict[str, str] = {}   # OSIS id -> canonical name
BOOK_NAMES: list[str] = []          # canonical names, canon order


def _register(name: str, osis: str, aliases: list[str]) -> None:
    if osis in OSIS_TO_BOOK:
        raise ValueError(f"duplicate OSIS id {osis}")
    OSIS_TO_BOOK[osis] = name
    BOOK_NAMES.append(name)
    for a in aliases:
        if a in _ALIAS and _ALIAS[a] != name:
            raise ValueError(f"alias {a!r} maps to both {_ALIAS[a]} and {name}")
        _ALIAS[a] = name


for _name, _osis, _aliases in _SINGLE:
    _register(_name, _osis, _aliases)
for _nums, _base, _osis_base, _base_aliases in _NUMBERED:
    for _n in _nums:
        _register(f"{_n} {_base}", f"{_n}{_osis_base}",
                  [p + a for p in _PREFIXES[_n] for a in _base_aliases])
if len(BOOK_NAMES) != 66:  # fail loudly at import time, not silently at scoring time
    raise ValueError(f"expected 66 books, built {len(BOOK_NAMES)}")


def _alias_pattern(alias: str) -> str:
    # literal words joined by \s+ so "1  John" and "1\nJohn" still match
    return r"\s+".join(re.escape(w) for w in alias.split(" "))


_ALT = "|".join(_alias_pattern(a) for a in sorted(_ALIAS, key=lambda a: (-len(a), a)))
_REF_RE = re.compile(
    # parser v2: a comma after the book is allowed ONLY before the word "chapter"
    # ("Psalms, chapter 23, verse 1"), and "and" may precede "verse" ("Chapter 19, and Verse 9").
    # Added after seeing these two formats in the model's locate answers; results are
    # reported under both parser v1 and v2 (see README).
    r"(?<![A-Za-z0-9])(?P<book>" + _ALT + r")\.?(?:,?\s*chapter\s+|\s*ch\.?\s*|\s*)"
    r"(?P<ch>\d{1,3})\s*(?::|\.|,?\s*(?:and\s+)?verses?\s+|,?\s*vv?\.?\s*)\s*(?P<v>\d{1,3})"
    r"(?:\s*[-\u2013\u2014]\s*(?P<v2>\d{1,3}))?(?![0-9])",
    re.IGNORECASE,
)


def parse_refs(text: str, max_chars: int = 4000) -> list[Ref]:
    """All book-chapter-verse references in `text`, in order of appearance.

    Limits (documented, not hidden): needs an explicit verse number ("Jude 3" alone is
    not parsed) and only the first 4000 chars are examined.
    """
    out = []
    for m in _REF_RE.finditer(text[:max_chars]):
        book = _ALIAS[re.sub(r"\s+", " ", m.group("book").lower())]
        v2 = m.group("v2")
        out.append(Ref(book, int(m.group("ch")), int(m.group("v")), int(v2) if v2 else None))
    return out


def parse_gold_ref(text: str) -> Ref:
    """Parse a dataset `expected_reference`; must be exactly one plain reference."""
    refs = parse_refs(text)
    if len(refs) != 1 or refs[0].verse_end is not None:
        raise ValueError(f"gold reference not a single plain reference: {text!r}")
    return refs[0]


def parse_osis(osis: str) -> Ref:
    """'Ps.23.1' -> Ref('Psalm', 23, 1, None); independent of the alias table."""
    book, ch, v = osis.split(".")
    return Ref(OSIS_TO_BOOK[book], int(ch), int(v), None)
