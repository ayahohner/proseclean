import pytest

RULE = "metaphorical-collective"


@pytest.mark.parametrize(("text", "word"), [
    ("A knot of people stood by the door.", "knot"),
    ("A sea of users signed up on launch day.", "sea"),
    ("The flood of visitors slowed the site.", "flood"),
    ("She answered a mountain of customers.", "mountain"),
    ("Knots of students formed in the hall.", "Knots"),
])
def test_flags_things_used_as_collectives(lint, text, word):
    assert [f.word for f in lint(text, RULE)] == [word]


@pytest.mark.parametrize("text", [
    "A crowd of people stood by the door.",
    "A team of engineers fixed it.",
    "A herd of cattle crossed the road.",
    "A row of people waited outside.",
    "The head of the team spoke.",
    "A box of kittens sat on the porch.",
    "A sea of data needs an index.",  # not people
    "A knot of rope held the boat.",
    "A group of people stood by the door.",
])
def test_passes_literal_collectives(lint, text):
    assert lint(text, RULE) == []


def test_project_nouns_and_allow(lint):
    assert [f.word for f in lint("A wave of users arrived.", RULE, rule={"nouns": ["wave"]})] == ["wave"]
    assert lint("A sea of users signed up.", RULE, rule={"allow": ["sea"]}) == []
