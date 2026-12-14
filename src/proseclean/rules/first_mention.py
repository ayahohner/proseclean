"""first-mention: a term presented as known on its first mention, as in "The
fast route runs from signal to response" in a post that has not yet mentioned
a route.

A subject of the form "the" + modifier + noun ("the fast route", "the
migration square") presupposes that the reader already knows the term. The
rule flags one when no earlier heading, paragraph, or cell of the file uses
its noun. It passes a definition ("The sealing latency is the time between
..."), a phrase that introduces itself with a modifier after the noun ("the
route that skips reflection", "the holdout below"), a term in the dictionary
("the command line"), modifiers that point within the text, such as "same",
"other", or "first", and a noun modifier the text has mentioned: after
"publish to npm", a reader infers "the npm package".

The test is a heuristic: a reader can also infer a term from a related one
("each machine sent its commands, so the network traffic ..."), so findings
are info.
"""

from __future__ import annotations

from collections.abc import Iterator

from nltk.corpus import wordnet as wn
from spacy.tokens import Doc, Token

from ..findings import Hit
from ..markdown import Segment

NAME = "first-mention"

CONTEXT = 0

SEVERITY = "info"

_SUBJECTS = {"nsubj", "nsubjpass"}
_PREMODIFIERS = {"amod", "compound"}
_POSTMODIFIERS = {"prep", "relcl", "acl", "appos"}
_POINTERS = {"below", "above", "here", "later"}
# Modifiers that pick out a thing within the text, not a term: "the same confusion".
_DEICTIC = {
    "same", "other", "whole", "entire", "first", "last", "next", "previous", "following", "only", "main",
    "final", "own", "general", "particular", "original", "current", "real", "actual", "former", "latter",
    "full", "usual", "obvious", "simple", "basic", "single", "wrong", "right", "opposite", "present",
    "second", "third",
}
_WORDS = {"NOUN", "PROPN", "VERB", "ADJ"}


def check(doc: Doc, seg: Segment, seen: set[str]) -> Iterator[Hit]:
    """``seen`` holds the lemmas of the file's earlier words; each file gets its own."""
    for tok in doc:
        if _presented_as_known(tok, seen):
            phrase = " ".join(t.text for t in [*_modifiers(tok), tok])
            message = f'"the {phrase}" is the first mention of "{tok.lemma_.lower()}", but "the" presents it as known; introduce or define it first'
            yield Hit(tok, message, {"term": phrase})
        if tok.pos_ in _WORDS:
            seen.add(tok.lemma_.lower())


def _presented_as_known(tok: Token, seen: set[str]) -> bool:
    if tok.dep_ not in _SUBJECTS or tok.pos_ != "NOUN" or tok.lemma_.lower() in seen or tok.ent_type_:
        return False
    return _definite_term(tok, seen) and not _introduced_in_place(tok) and not _dictionary_term(tok)


def _modifiers(tok: Token) -> list[Token]:
    return [k for k in tok.children if k.dep_ in _PREMODIFIERS and k.i < tok.i]


def _definite_term(tok: Token, seen: set[str]) -> bool:
    """ "the fast route", not "a fast route", "the route", "the same route", or,
    after "npm" has come up, "the npm package" """
    definite = any(k.dep_ == "det" and k.lower_ == "the" for k in tok.children)
    modifiers = _modifiers(tok)
    return definite and bool(modifiers) and not any(_anchored(k, seen) for k in modifiers)


def _anchored(modifier: Token, seen: set[str]) -> bool:
    """A modifier that points within the text, or a noun or name the text has
    mentioned, from which the reader infers the term."""
    pointing = modifier.lower_ in _DEICTIC or modifier.tag_ in ("JJS", "JJR", "CD")
    return pointing or (modifier.pos_ in ("NOUN", "PROPN") and modifier.lemma_.lower() in seen)


def _dictionary_term(tok: Token) -> bool:
    """ "the command line" is general vocabulary, which WordNet lists; "the fast route" is not."""
    words = [k.lower_ for k in _modifiers(tok)] + [tok.lemma_.lower()]
    return bool(wn.synsets("_".join(words), pos=wn.NOUN))


def _introduced_in_place(tok: Token) -> bool:
    """ "the route that skips reflection", "the holdout below", "The sealing latency is the time ..." """
    after = any(k.i > tok.i and (k.dep_ in _POSTMODIFIERS or k.lower_ in _POINTERS) for k in tok.children)
    verb = tok.head
    defines = verb.lemma_ == "be" and any(k.dep_ == "attr" for k in verb.children)
    return after or defines
