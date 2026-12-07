from types import SimpleNamespace

import pytest

from docval.agents import ClaudeValidator, build_chain, split_claims


@pytest.fixture(scope="module")
def chain():
    return build_chain()


def _one(chain, case, claim):
    return chain.invoke({"case_id": case, "claims": [claim]})["verdicts"][0]


@pytest.mark.parametrize("claim,label", [
    ("The repair estimate prepared in Xactimate was $18,450.", "SUPPORTED"),
    ("The repair estimate prepared in Xactimate was $19,450.", "CONTRADICTED"),
    ("Mould growth was found in the dining room drywall.", "CONTRADICTED"),
    ("A plumber charged $350 to replace the supply line.", "NOT_FOUND"),
])
def test_homeowners_examples(chain, claim, label):
    assert _one(chain, "HO-2026-04417", claim)["label"] == label


def test_wrong_date_is_contradicted(chain):
    v = _one(chain, "PA-2026-88120", "The accident happened on 12 February 2026.")
    assert v["label"] == "CONTRADICTED" and "12/02/2026" in v["reason"]


def test_unknown_person(chain):
    v = _one(chain, "WC-2026-30561", "A co-worker named Elena Brooks witnessed the incident.")
    assert v["label"] == "SUPPORTED"


def test_report_from_summary(chain):
    summary = "The claim was accepted as compensable on 20 January 2026. The MRI was approved on 28 January 2026."
    report = chain.invoke({"case_id": "WC-2026-30561", "summary": summary})
    assert report["counts"] == {"SUPPORTED": 1, "CONTRADICTED": 1, "NOT_FOUND": 0}
    assert report["status"] == "NEEDS REVIEW"
    assert report["fixes"][0]["problem"] == "CONTRADICTED"


def test_chain_batches(chain):
    out = chain.batch([{"case_id": "HO-2026-04417", "claims": ["No mould growth was found."]},
                       {"case_id": "PA-2026-88120", "claims": ["The vehicle was not a total loss."]}])
    assert [o["verdicts"][0]["label"] for o in out] == ["SUPPORTED", "SUPPORTED"]


def test_split_claims():
    text = "- First point about the claim.\n- Second point here, with $5.\n\nThe third sentence is here. Too short."
    assert split_claims(text) == ["First point about the claim.", "Second point here, with $5.",
                                  "The third sentence is here."]  # fragments under four words are dropped


def test_claude_validator_with_fake_client():
    block = SimpleNamespace(type="tool_use", input={"label": "CONTRADICTED", "reason": "file says denied"})
    calls = []
    client = SimpleNamespace(messages=SimpleNamespace(create=lambda **kw: calls.append(kw) or SimpleNamespace(content=[block])))
    chain = build_chain(ClaudeValidator(client=client, model="m"))
    v = chain.invoke({"case_id": "WC-2026-30561", "claims": ["The MRI was approved."]})["verdicts"][0]
    assert v["label"] == "CONTRADICTED"
    assert calls[0]["tool_choice"] == {"type": "tool", "name": "verdict"}
