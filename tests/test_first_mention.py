import pytest

from proseclean.config import Config
from proseclean.linter import Linter

RULE = "first-mention"


def test_flags_a_term_presented_as_known(lint):
    # From "Knots across depths": no route has been mentioned.
    text = "Knots are held at different depths.\n\nThe fast route runs from signal through appraisal to response.\n"
    [finding] = lint(text, RULE)
    assert finding.data["term"] == "fast route"
    assert finding.severity == "info"


@pytest.mark.parametrize("text", [
    "A signal takes a fast route or a slow one.\n\nThe fast route skips reflection.\n",
    "## Routes\n\nThe fast route skips reflection.\n",
    "The sealing latency is the time between supplying a value and its admission.",
    "The refund holdout below selects a resolver at random.",
    "The route that skips reflection is fast.",
    "The same confusion keeps coming back.",
    "A fast route skips reflection.",
    "The route skips reflection.",
    "The command line has a stage command.",
    "Publish it to npm. The npm package runs the same release.",
])
def test_passes_terms_introduced_earlier_or_in_place(lint, text):
    assert lint(text, RULE) == []


def test_each_file_starts_unseen():
    linter = Linter(Config(), only={RULE})
    assert linter.lint("A fast route skips reflection.\n", "a.md") == []
    assert len(linter.lint("The fast route skips reflection.\n", "b.md")) == 1
