"""Check an AI-written summary against its claim file.

    python -m docval check HO-2026-04417 data/summaries/HO-2026-04417.md
    python -m docval check HO-2026-04417 summary.md --validator claude --json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .agents import ClaudeValidator, RuleValidator, build_chain
from .sources import list_cases

ICON = {"SUPPORTED": "OK ", "CONTRADICTED": "BAD", "NOT_FOUND": "?? "}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="docval")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("case_id", choices=list_cases())
    c.add_argument("summary_file")
    c.add_argument("--validator", choices=["rules", "claude"], default="rules")
    c.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)

    validator = ClaudeValidator() if a.validator == "claude" else RuleValidator()
    report = build_chain(validator).invoke({"case_id": a.case_id,
                                            "summary": Path(a.summary_file).read_text(encoding="utf-8")})
    if a.json:
        print(json.dumps(report, indent=2))
        return
    print(f"\n{report['case']}: {report['status']}  (supported {report['accuracy_score']:.0%}, {report['counts']})\n")
    for v in report["verdicts"]:
        print(f"[{ICON[v['label']]}] {v['claim']}")
        if v["label"] != "SUPPORTED":
            print(f"      -> {v['reason']}")


if __name__ == "__main__":
    main()
