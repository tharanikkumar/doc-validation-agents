"""Pull checkable facts out of a sentence: amounts, numbers, dates, ids, names, polarity.

These are what usually goes wrong when an LLM summarises a claim file: a
transposed figure, the wrong date, the wrong person, or "approved" where the
file says "denied".
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

MONTHS = {m: i for i, m in enumerate(
    ["january", "february", "march", "april", "may", "june", "july", "august", "september",
     "october", "november", "december"], 1)}
NUMBER_WORDS = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
    "sixteen seventeen eighteen nineteen twenty".split())}
NUMBER_WORDS.update({"thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "hundred": 100})

DATE = re.compile(
    r"\b(\d{1,2})\s+(" + "|".join(MONTHS) + r")\s+(\d{4})\b"
    r"|\b(" + "|".join(MONTHS) + r")\s+(\d{1,2}),?\s+(\d{4})\b"
    r"|\b(\d{4})-(\d{2})-(\d{2})\b",
    re.IGNORECASE,
)
IDENT = re.compile(r"\b[A-Z][A-Z0-9]*(?:-[A-Z0-9]+)+\b|\b[A-Z0-9]{10,}\b")
MONEY = re.compile(r"\$\s?(\d[\d,]*(?:\.\d+)?)")
PERCENT = re.compile(r"(\d+(?:\.\d+)?)\s?%|(\d+)/(\d+)\b")
NUMBER = re.compile(r"(?<![\w.$])(\d+(?:,\d{3})*(?:\.\d+)?)(?![\w%])|(?<![\w$])(\d+)(?=-(?:pound|day|week|year|month|hour|foot|inch|mile))")
NAME = re.compile(r"(?:\b(?:Dr|Mr|Ms|Mrs)\.\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)|\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+))")

NEGATION = re.compile(r"\b(no|not|never|none|without|neither|nor|cannot|isn't|wasn't|weren't|didn't|doesn't|"
                      r"hasn't|haven't|won't)\b", re.IGNORECASE)
ANTONYMS = [
    ("approved", "denied"), ("accepted", "denied"), ("accepted", "rejected"), ("covered", "excluded"),
    ("covered", "not covered"), ("compensable", "not compensable"), ("found", "no"), ("applies", "does not apply"),
    ("open", "closed"), ("refunded", "retained"), ("increased", "decreased"),
]


@dataclass
class Facts:
    money: set[float] = field(default_factory=set)
    percent: set[float] = field(default_factory=set)
    numbers: set[float] = field(default_factory=set)
    dates: set[tuple[int, int, int]] = field(default_factory=set)
    ids: set[str] = field(default_factory=set)
    names: set[str] = field(default_factory=set)
    negated: bool = False

    def checkable(self) -> list[tuple[str, object]]:
        out: list[tuple[str, object]] = []
        for kind in ("money", "percent", "numbers", "dates", "ids"):
            out += [(kind, v) for v in getattr(self, kind)]
        return out


def _num(s: str) -> float:
    return float(s.replace(",", ""))


def extract(text: str) -> Facts:
    f = Facts()
    rest = text
    for m in DATE.finditer(text):
        g = m.groups()
        if g[0]:
            f.dates.add((int(g[2]), MONTHS[g[1].lower()], int(g[0])))
        elif g[3]:
            f.dates.add((int(g[5]), MONTHS[g[3].lower()], int(g[4])))
        else:
            f.dates.add((int(g[6]), int(g[7]), int(g[8])))
    rest = DATE.sub(" ", rest)
    f.ids = set(IDENT.findall(rest))
    rest = IDENT.sub(" ", rest)
    f.money = {_num(x) for x in MONEY.findall(rest)}
    rest = MONEY.sub(" ", rest)
    for a, b, c in PERCENT.findall(rest):
        if a:
            f.percent.add(float(a))
        else:
            f.percent.update({float(b), float(c)})
    rest = PERCENT.sub(" ", rest)
    for a, b in NUMBER.findall(rest):
        v = _num(a or b)
        if not 1900 <= v <= 2100:  # bare years are context, not facts to compare
            f.numbers.add(v)
    for w in re.findall(r"[a-z]+", text.lower()):
        if w in NUMBER_WORDS and w not in ("zero", "one"):
            f.numbers.add(float(NUMBER_WORDS[w]))
    f.names = {(a or b).strip() for a, b in NAME.findall(text)}
    f.negated = bool(NEGATION.search(text))
    return f


def polarity_conflict(claim: str, evidence: str) -> bool:
    """True when the claim and evidence take opposite sides of the same predicate."""
    c, e = claim.lower(), evidence.lower()
    for pos, neg in ANTONYMS:
        if re.search(rf"\b{pos}\b", c) and re.search(rf"\b{neg}\b", e) and not re.search(rf"\b{pos}\b", e):
            return True
        if re.search(rf"\b{neg}\b", c) and re.search(rf"\b{pos}\b", e) and not re.search(rf"\b{neg}\b", e):
            return True
    return False
