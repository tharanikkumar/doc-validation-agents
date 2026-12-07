"""Source documents and hybrid evidence retrieval (BM25 + LSA vectors in FAISS)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parent.parent
CASES = ROOT / "data" / "cases"

STOP = set("a an the of to and or in on for is are was were be been by with at as it its this that from any "
           "his her he she him their they we our was had has have which who when while about after before "
           "under over into than then so".split())
TOKEN = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)*")
SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")


def tokenize(text: str, content: bool = False) -> list[str]:
    toks = TOKEN.findall(text.lower().replace("-", " "))
    return [t for t in toks if t not in STOP] if content else toks


def stem(w: str) -> str:
    for suf in ("ing", "ed", "es", "s"):
        if len(w) > 4 and w.endswith(suf):
            return w[: -len(suf)]
    return w


def content_words(text: str) -> set[str]:
    return {stem(w) for w in tokenize(text, content=True)}


@dataclass
class Evidence:
    id: str
    text: str
    section: str


def evidence_units(case_id: str, text: str) -> list[Evidence]:
    """Sentences, 'Key: value' lines and table rows, each with its section heading."""
    units, section = [], ""
    for line in text.splitlines():
        s = line.strip()
        if not s or set(s) <= set("|-: "):
            continue
        if s.startswith("#"):
            section = s.lstrip("# ").strip()
            continue
        if s.startswith("|"):
            cells = [c.strip() for c in s.strip("|").split("|")]
            if cells and cells[0].lower() in ("item", "field"):
                continue
            pieces = [": ".join(cells)]
        else:
            pieces = SENT.split(s)
        for p in pieces:
            units.append(Evidence(id=f"{case_id}:{len(units):03d}", text=p.strip(), section=section))
    return units


class EvidenceIndex:
    def __init__(self, units: list[Evidence], rrf_k: int = 30):
        self.units, self.rrf_k = units, rrf_k
        texts = [f"{u.section}. {u.text}" for u in units]
        self.bm25 = BM25Okapi([[stem(t) for t in tokenize(x, content=True)] for x in texts])
        self.tfidf = TfidfVectorizer(tokenizer=lambda s: [stem(t) for t in tokenize(s, content=True)],
                                     token_pattern=None, ngram_range=(1, 2), sublinear_tf=True)
        x = self.tfidf.fit_transform(texts)
        k = max(2, min(64, x.shape[0] - 1, x.shape[1] - 1))
        self.svd = TruncatedSVD(n_components=k, random_state=0).fit(x)
        emb = self._embed(texts)
        self.index = faiss.IndexFlatIP(emb.shape[1])
        self.index.add(emb)

    def _embed(self, texts: list[str]) -> np.ndarray:
        z = self.svd.transform(self.tfidf.transform(texts)).astype("float32")
        return z / (np.linalg.norm(z, axis=1, keepdims=True) + 1e-9)

    def search(self, query: str, k: int = 3) -> list[Evidence]:
        n = len(self.units)
        b = np.argsort(-self.bm25.get_scores([stem(t) for t in tokenize(query, content=True)]), kind="stable")
        _, d = self.index.search(self._embed([query]), n)
        score = np.zeros(n)
        for ranking in (b, d[0]):
            for r, i in enumerate(ranking):
                score[int(i)] += 1 / (self.rrf_k + r + 1)
        return [self.units[i] for i in np.argsort(-score, kind="stable")[:k]]


def load_case(case_id: str, directory: Path = CASES) -> str:
    return (directory / f"{case_id}.md").read_text(encoding="utf-8")


def list_cases(directory: Path = CASES) -> list[str]:
    return sorted(p.stem for p in directory.glob("*.md"))
