"""Quality bar on the labelled set: the agents must stay well ahead of the keyword baseline."""

from docval.agents import KeywordBaseline, RuleValidator
from docval.evaluate import load_claims, run, scores


def test_agents_beat_baseline():
    claims = load_claims()
    gold = [c["label"] for c in claims]
    agents = scores(gold, run(RuleValidator(), claims), claims)
    base = scores(gold, run(KeywordBaseline(), claims), claims)
    assert agents["accuracy"] >= 0.88
    assert agents["errors_caught"] >= 0.85
    assert agents["false_alarms"] <= 3
    assert agents["accuracy"] - base["accuracy"] >= 0.25
