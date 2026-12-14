import pytest

RULE = "missing-actor"


# From "Knots across depths".
@pytest.mark.parametrize(("text", "kind"), [
    ("A knot shapes what gets noticed.", "passive"),
    ("The conceptual and associative depths are written.", "passive"),
    ("Knots laid down through intense experience rarely yield to concepts alone.", "passive"),
    ("Protective layers may need peeling before the root is reachable.", "gerund"),
    ("Accretion happens at every layer.", "event"),
    ("Learning occurs in every depth.", "event"),
    ("Reflection takes place later.", "event"),
])
def test_flags_clauses_without_their_actor(lint, text, kind):
    assert [f.data["kind"] for f in lint(text, RULE)] == [kind]


@pytest.mark.parametrize("text", [
    "The file is stored on disk.",
    "You notice what fits the knot.",
    "The chapters were written by two authors.",
    "You may need to peel the protective layers.",
    "People accrete beliefs at every layer.",
    "The storm happens every winter.",
    "The meeting happens at noon.",
    "The layers need water.",
    "A written rule is easier to follow.",
])
def test_passes_clauses_that_name_their_actor_or_need_none(lint, text):
    assert lint(text, RULE) == []


def test_project_lists_extend_and_allow(lint):
    assert lint("The rows are counted.", RULE) == []
    assert len(lint("The rows are counted.", RULE, rule={"passive": ["count"]})) == 1
    assert lint("The depths are written.", RULE, rule={"allow": ["write"]}) == []


def test_messages_name_the_actor_to_add(lint):
    [finding] = lint("Accretion happens at every layer.", RULE)
    assert '"people accrete"' in finding.message


@pytest.mark.parametrize("text", [
    "One product is usually written in many languages.",
    "The test replaces each resolver with values written into the test.",
    "No nontrivial property of arbitrary programs can be decided.",
    "The scorer is a function of the view learned from data.",
    "The records never need ordering against one another.",
])
def test_passes_what_machines_do_and_the_medium_of_writing(lint, text):
    assert lint(text, RULE) == []
