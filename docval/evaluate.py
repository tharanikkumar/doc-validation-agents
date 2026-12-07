"""Score validators on the labelled claims set.

    python -m docval.evaluate                 # rules vs keyword baseline
    python -m docval.evaluate --with-claude   # adds the Claude validator (needs ANTHROPIC_API_KEY)
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from .agents import Case, ClaudeValidator, KeywordBaseline, RuleValidator, build_chain
from .sources import ROOT

LABELS = ["SUPPORTED", "CONTRADICTED", "NOT_FOUND"]
DATA = ROOT / "data" / "labels" / "claims.jsonl"


def load_claims(path: Path = DATA) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def run(validator, claims: list[dict]) -> list[str]:
    chain = build_chain(validator)
    by_case = defaultdict(list)
    for c in claims:
        by_case[c["case"]].append(c)
    pred = {}
    for case_id, items in by_case.items():
        report = chain.invoke({"case_id": case_id, "claims": [c["claim"] for c in items]})
        for item, v in zip(items, report["verdicts"]):
            pred[item["id"]] = v["label"]
    return [pred[c["id"]] for c in claims]


def scores(gold: list[str], pred: list[str], claims: list[dict]) -> dict:
    out = {"accuracy": sum(g == p for g, p in zip(gold, pred)) / len(gold)}
    f1s = {}
    for lab in LABELS:
        tp = sum(g == p == lab for g, p in zip(gold, pred))
        fp = sum(p == lab and g != lab for g, p in zip(gold, pred))
        fn = sum(g == lab and p != lab for g, p in zip(gold, pred))
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1s[lab] = {"precision": prec, "recall": rec, "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0}
    out["per_label"] = f1s
    out["macro_f1"] = sum(v["f1"] for v in f1s.values()) / len(LABELS)
    # an error is "caught" when the validator does not call it SUPPORTED
    errors = [(c, p) for c, p in zip(claims, pred) if c["label"] != "SUPPORTED"]
    out["errors_caught"] = sum(p != "SUPPORTED" for _, p in errors) / len(errors)
    by_type = defaultdict(lambda: [0, 0])
    for c, p in errors:
        by_type[c["error_type"]][1] += 1
        by_type[c["error_type"]][0] += p == c["label"]
    out["exact_by_error_type"] = {k: f"{a}/{b}" for k, (a, b) in sorted(by_type.items())}
    out["false_alarms"] = sum(c["label"] == "SUPPORTED" and p != "SUPPORTED" for c, p in zip(claims, pred))
    out["confusion"] = {g: dict(Counter(p for gg, p in zip(gold, pred) if gg == g)) for g in LABELS}
    return out


def markdown(results: dict[str, dict], n: int) -> str:
    lines = [f"{n} labelled statements from 3 claim files\n",
             "| Validator | Accuracy | Macro F1 | Errors caught | False alarms | Contradiction F1 | Not-found F1 |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    for name, r in results.items():
        lines.append(f"| {name} | {r['accuracy']:.1%} | {r['macro_f1']:.3f} | {r['errors_caught']:.1%} | "
                     f"{r['false_alarms']} | {r['per_label']['CONTRADICTED']['f1']:.3f} | "
                     f"{r['per_label']['NOT_FOUND']['f1']:.3f} |")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--with-claude", action="store_true")
    a = ap.parse_args()
    claims = load_claims()
    gold = [c["label"] for c in claims]
    validators = {"keyword baseline": KeywordBaseline(), "fact-checking agents (rules)": RuleValidator()}
    if a.with_claude:
        validators["fact-checking agents (Claude)"] = ClaudeValidator()
    results = {name: scores(gold, run(v, claims), claims) for name, v in validators.items()}
    out = ROOT / "eval"
    out.mkdir(exist_ok=True)
    (out / "results.json").write_text(json.dumps(results, indent=2))
    md = markdown(results, len(claims))
    (out / "results.md").write_text(md)
    print(md)
    for name, r in results.items():
        print(name, "exact label by error type:", r["exact_by_error_type"])


if __name__ == "__main__":
    Case._cache.clear()
    main()
