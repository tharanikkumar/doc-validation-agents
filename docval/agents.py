"""The validation agents and the LangChain pipeline that connects them.

    summary ─► ClaimSplitter ─► EvidenceRetriever ─► Validator ─► ReportWriter ─► report

* ClaimSplitter     – breaks an AI-written summary into atomic, checkable statements
* EvidenceRetriever – hybrid search over the case file for the 3 most relevant passages
* Validator         – labels each statement SUPPORTED / CONTRADICTED / NOT_FOUND with a reason
                      (rule-based fact checker offline; Claude as an NLI judge with a key)
* ReportWriter      – scores the summary and lists what to fix, with the source line for each

Every agent is a LangChain ``Runnable``, so the chain supports ``invoke``,
``batch`` and streaming, and any step can be swapped (e.g. the Claude validator).
"""

from __future__ import annotations

import os
import re
from dataclasses import asdict, dataclass, field
from typing import Literal

from langchain_core.runnables import Runnable, RunnableLambda

from .facts import Facts, extract, polarity_conflict
from .sources import SENT, Evidence, EvidenceIndex, content_words, evidence_units, load_case

Label = Literal["SUPPORTED", "CONTRADICTED", "NOT_FOUND"]


@dataclass
class Verdict:
    claim: str
    label: Label
    reason: str
    evidence: list[str] = field(default_factory=list)
    support: float = 0.0


# ------------------------------------------------------------------ splitter
def split_claims(summary: str) -> list[str]:
    text = re.sub(r"^\s*[-*\d.]+\s+", "", summary, flags=re.MULTILINE)
    out = []
    for para in re.split(r"\n\s*\n|\n", text):
        for s in SENT.split(para.strip()):
            s = s.strip()
            if len(s.split()) >= 4 and not s.startswith("#"):
                out.append(s)
    return out


# ------------------------------------------------------------------ rule validator
def _support(claim_words: set[str], evidence: str) -> float:
    if not claim_words:
        return 0.0
    return len(claim_words & content_words(evidence)) / len(claim_words)


def _numeric_words(words: set[str]) -> set[str]:
    return {w for w in words if re.fullmatch(r"[\d.,]+", w)}


class RuleValidator:
    """Deterministic fact checker: topical support + fact-by-fact comparison + polarity."""

    name = "rules"

    def __init__(self, min_support: float = 0.5, contradiction_support: float = 0.4):
        self.min_support = min_support
        self.contradiction_support = contradiction_support

    def validate(self, claim: str, evidence: list[Evidence], source: str, source_facts: Facts) -> Verdict:
        words = content_words(claim)
        words -= _numeric_words(words)
        # the passage that matches the claim best (section heading included) is the authority for its facts
        scored = sorted(evidence, key=lambda e: -_support(words, f"{e.section} {e.text}"))
        best = scored[0]
        top2 = " ".join(f"{e.section} {e.text}" for e in scored[:2])
        # a claim may merge two sentences of the file, so support is measured over the top two passages
        sup = max(_support(words, f"{best.section} {best.text}"), _support(words, top2) - 0.1)
        ev_text = " ".join(e.text for e in evidence)
        cf, ef, bf = extract(claim), extract(ev_text), extract(best.text)
        shown = [e.text for e in scored]

        # 1. facts: every amount, number, date and id in the claim must be in the matching passage
        for kind, value in cf.checkable():
            if value in getattr(bf, kind):
                continue
            if getattr(bf, kind) and sup >= self.contradiction_support:
                return Verdict(claim, "CONTRADICTED", f"{kind[:-1] if kind.endswith('s') else kind} "
                               f"{_fmt(value)} does not match the file: '{best.text}'", shown, sup)
            if value in getattr(ef, kind):
                continue
            if value not in getattr(source_facts, kind):
                return Verdict(claim, "NOT_FOUND", f"{_fmt(value)} does not appear in the file", shown, sup)

        # 2. people and organisations named in the claim must exist in the file
        for name in cf.names:
            if name not in source and name.split()[-1] not in source:
                if ef.names and sup >= self.contradiction_support:
                    return Verdict(claim, "CONTRADICTED", f"'{name}' is not who the file names: '{best.text}'",
                                   shown, sup)
                return Verdict(claim, "NOT_FOUND", f"'{name}' is not mentioned in the file", shown, sup)

        # 3. polarity: approved vs denied, found vs not found
        if sup >= self.min_support and (polarity_conflict(claim, best.text) or cf.negated != bf.negated):
            return Verdict(claim, "CONTRADICTED", f"the file says the opposite: '{best.text}'", shown, sup)

        if sup < self.min_support:
            return Verdict(claim, "NOT_FOUND", "no passage in the file supports this statement", shown, sup)
        return Verdict(claim, "SUPPORTED", f"supported by: '{best.text}'", shown, sup)


def _fmt(v) -> str:
    if isinstance(v, tuple):
        return f"{v[2]:02d}/{v[1]:02d}/{v[0]}"
    if isinstance(v, float) and v.is_integer():
        return f"{int(v):,}"
    return str(v)


# ------------------------------------------------------------------ Claude validator
VERDICT_TOOL = {
    "name": "verdict",
    "description": "Record whether the claim is supported by the evidence.",
    "input_schema": {
        "type": "object",
        "properties": {
            "label": {"type": "string", "enum": ["SUPPORTED", "CONTRADICTED", "NOT_FOUND"]},
            "reason": {"type": "string"},
        },
        "required": ["label", "reason"],
    },
}


class ClaudeValidator:
    """Claude as a natural-language-inference judge over the retrieved evidence."""

    name = "claude"

    def __init__(self, client=None, model: str | None = None):
        if client is None:
            import anthropic
            client = anthropic.Anthropic()
        self.client = client
        self.model = model or os.getenv("DOCVAL_MODEL", "claude-sonnet-5-5")

    def validate(self, claim, evidence, source, source_facts) -> Verdict:
        ev = "\n".join(f"- {e.text}" for e in evidence)
        resp = self.client.messages.create(
            model=self.model, max_tokens=300, tools=[VERDICT_TOOL],
            tool_choice={"type": "tool", "name": "verdict"},
            system="You check statements from AI-written insurance claim summaries against the claim file. "
                   "SUPPORTED: the evidence states it. CONTRADICTED: the evidence states something incompatible "
                   "(different amount, date, person, or outcome). NOT_FOUND: the evidence neither confirms nor "
                   "contradicts it. Judge only from the evidence.",
            messages=[{"role": "user", "content": f"Evidence:\n{ev}\n\nStatement: {claim}"}],
        )
        out = next(b.input for b in resp.content if getattr(b, "type", "") == "tool_use")
        return Verdict(claim, out["label"], out["reason"], [e.text for e in evidence])


# ------------------------------------------------------------------ baseline
class KeywordBaseline:
    """What a simple checker does: mark a claim supported if enough of its words appear in one passage."""

    name = "keyword"

    def __init__(self, threshold: float = 0.5):
        self.threshold = threshold

    def validate(self, claim, evidence, source, source_facts) -> Verdict:
        words = set(re.findall(r"[a-z0-9]+", claim.lower()))
        best = max((len(words & set(re.findall(r"[a-z0-9]+", e.text.lower()))) / max(len(words), 1), e.text)
                   for e in evidence)
        label = "SUPPORTED" if best[0] >= self.threshold else "NOT_FOUND"
        return Verdict(claim, label, f"keyword overlap {best[0]:.2f}", [best[1]], best[0])


# ------------------------------------------------------------------ report
def write_report(case_id: str, verdicts: list[Verdict]) -> dict:
    n = len(verdicts)
    counts = {k: sum(v.label == k for v in verdicts) for k in ("SUPPORTED", "CONTRADICTED", "NOT_FOUND")}
    score = counts["SUPPORTED"] / n if n else 0.0
    status = "PASS" if counts["CONTRADICTED"] == 0 and score >= 0.8 else "NEEDS REVIEW"
    if counts["CONTRADICTED"] >= 2:
        status = "FAIL"
    fixes = [{"claim": v.claim, "problem": v.label, "reason": v.reason,
              "source": v.evidence[0] if v.evidence else None}
             for v in verdicts if v.label != "SUPPORTED"]
    return {"case": case_id, "status": status, "accuracy_score": round(score, 3), "counts": counts,
            "fixes": fixes, "verdicts": [asdict(v) for v in verdicts]}


# ------------------------------------------------------------------ chain
class Case:
    """A case file prepared for checking (evidence index + facts), cached per case id."""

    _cache: dict[str, "Case"] = {}

    def __init__(self, case_id: str, text: str):
        self.id, self.text = case_id, text
        self.units = evidence_units(case_id, text)
        self.index = EvidenceIndex(self.units)
        self.facts = extract(" ".join(u.text for u in self.units))

    @classmethod
    def get(cls, case_id: str) -> "Case":
        if case_id not in cls._cache:
            cls._cache[case_id] = cls(case_id, load_case(case_id))
        return cls._cache[case_id]


def build_chain(validator=None, k: int = 3) -> Runnable:
    """LangChain pipeline: {"case_id", "summary"} -> report dict."""
    validator = validator or RuleValidator()

    def splitter(inp: dict) -> dict:
        return {**inp, "claims": inp.get("claims") or split_claims(inp["summary"])}

    def retriever(inp: dict) -> dict:
        case = Case.get(inp["case_id"])
        return {**inp, "evidence": [case.index.search(c, k=k) for c in inp["claims"]]}

    def checker(inp: dict) -> dict:
        case = Case.get(inp["case_id"])
        verdicts = [validator.validate(c, ev, case.text, case.facts)
                    for c, ev in zip(inp["claims"], inp["evidence"])]
        return {**inp, "verdicts": verdicts}

    def reporter(inp: dict) -> dict:
        return write_report(inp["case_id"], inp["verdicts"])

    return (RunnableLambda(splitter).with_config(run_name="ClaimSplitter")
            | RunnableLambda(retriever).with_config(run_name="EvidenceRetriever")
            | RunnableLambda(checker).with_config(run_name=f"Validator[{validator.name}]")
            | RunnableLambda(reporter).with_config(run_name="ReportWriter"))
