import pytest

RULE = "status-leak"
NAMES = {"names": ["Inner Graph"]}


# From "Knots across depths".
@pytest.mark.parametrize(("text", "word"), [
    ("Your own, mapped with Inner Graph (forthcoming).", "Inner"),
    ("The sensorimotor depth is in development.", "in"),
    ("A map of held patterns is coming soon.", "coming"),
    ("The method is TBD.", "TBD"),
    ("The conceptual and associative depths are written.", "written"),
])
def test_flags_project_status(lint, text, word):
    found = lint(text, RULE, rule=NAMES)
    assert word in [f.word for f in found]


@pytest.mark.parametrize("text", [
    "The parser is written in Python.",
    "The chapters were written by two authors.",
    "Development of the self takes years.",
    "A graph of inner states.",
    "The forthright reply helped.",
    "A release that changes what a value means, rather than how it is written, needs a new name.",
])
def test_passes_prose_without_status(lint, text):
    assert lint(text, RULE, rule=NAMES) == []


def test_project_phrases_and_default_severity(lint):
    [finding] = lint("The catalog ships next spring.", RULE, rule={"phrases": ["next spring"]})
    assert finding.severity == "warning"
    assert lint("The Inner Graph maps it.", RULE) == []  # no names configured
