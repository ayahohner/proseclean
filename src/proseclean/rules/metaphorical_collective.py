"""metaphorical-collective: a thing used as a collective noun for people or
animals, such as "a knot of people", "a sea of users", or "a flood of
visitors".

Flags "N1 of N2" when N2 names people or animals and N1 is a concrete thing
that WordNet also records as a loose group or an indefinite amount: N1 has an
object, artifact, substance, shape, phenomenon, or plant sense, and a group or
quantity sense that is not an organized group (a crowd, a team, a herd), a
spatial formation (a row, a line), or a unit (a head of cattle). The group
sense records the metaphor, so "knot" is flagged although its first sense is
"a tight cluster of people". Name the group literally: "a group of", "a crowd
of", "several", or a number.

``nouns`` adds collectives that WordNet does not record, such as "wave" or
"wall"; ``allow`` exempts some.
"""

from __future__ import annotations

from collections.abc import Iterator
from functools import lru_cache

from nltk.corpus import wordnet as wn
from spacy.tokens import Doc, Token

from ..findings import Hit
from ..lexicon import AGENT, _roots, wordnet_class
from ..markdown import Segment

NAME = "metaphorical-collective"

CONTEXT = 0

_CONCRETE = {"noun.object", "noun.artifact", "noun.substance", "noun.shape", "noun.phenomenon", "noun.plant"}
_COLLECTIVE = ("group.n.01", "large_indefinite_quantity.n.01")
_LITERAL = {
    "social_group.n.01", "organization.n.01", "gathering.n.01", "animal_group.n.01", "kin.n.01", "unit.n.03",
    "people.n.01", "system.n.02", "formation.n.01", "array.n.01", "class.n.01",
}


def nouns(rule: dict) -> tuple[frozenset[str], frozenset[str]]:
    """The collectives the project adds, and the ones it allows."""
    return frozenset(rule.get("nouns", [])), frozenset(rule.get("allow", []))


def check(doc: Doc, seg: Segment, added: frozenset[str], allowed: frozenset[str]) -> Iterator[Hit]:
    for tok in doc:
        members = _members(tok)
        lemma = tok.lemma_.lower()
        if members and lemma not in allowed and (lemma in added or metaphorical(lemma)):
            phrase = f"{tok.text} of {members.text}"
            yield Hit(tok, f'"{phrase}" uses a thing as a collective noun; name the group literally, as in "a group of {members.text}" or a number', {"phrase": phrase})


def _members(tok: Token) -> Token | None:
    """The people or animals in "a knot of people"."""
    objects = (o for k in tok.children if k.lower_ == "of" for o in k.children if o.dep_ == "pobj")
    return next((o for o in objects if _animate(o)), None) if tok.pos_ == "NOUN" else None


def _animate(tok: Token) -> bool:
    return tok.pos_ == "NOUN" and wordnet_class(tok.lemma_.lower()) == AGENT


@lru_cache(maxsize=None)
def metaphorical(lemma: str) -> bool:
    """Whether the noun is a concrete thing that WordNet also records as a loose group."""
    synsets = wn.synsets(lemma, pos=wn.NOUN)
    collective = [r for r in map(_collective, synsets) if r]
    concrete = any(s.lexname() in _CONCRETE for s in synsets)
    return concrete and bool(collective) and not any(r & _LITERAL for r in collective)


def _collective(synset) -> set[str]:
    """The hypernyms of a group or large-amount sense, or nothing for other senses."""
    roots = _roots(synset)
    return roots if synset.name() not in _COLLECTIVE and roots.intersection(_COLLECTIVE) else set()
