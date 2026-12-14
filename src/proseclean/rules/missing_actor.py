"""missing-actor: a clause about something people do, with the people left out.

- An agentless passive of a verb whose literal subject is a person: "what gets
  noticed", "the conceptual depths are written", "knots laid down through
  intense experience". A verb that machines also do, such as "store", passes:
  "the file is stored on disk".
- A verb that takes a gerund of one of those verbs as a passive:
  "protective layers may need peeling".
- An event verb whose subject is a noun made from a verb: "accretion happens
  at every layer", "learning occurs".

Naming the actor ("you notice", "you may need to peel") also shows the reader
who the sentence is about. The verb lists are in ``data/actors.toml``; a
project adds verbs to them, and silences a verb with an allow entry.
"""

from __future__ import annotations

import tomllib
from collections.abc import Iterator
from dataclasses import dataclass
from functools import lru_cache
from importlib import resources

from nltk.corpus import wordnet as wn
from spacy.tokens import Doc, Token

from ..findings import Hit
from ..markdown import Segment

NAME = "missing-actor"

CONTEXT = 0

_PASSIVE_MARKS = {"auxpass", "nsubjpass", "csubjpass"}
_PARTICLES = {"prt", "advmod"}
_SUBJECTS = {"nsubj", "csubj"}
_MEDIUM = {"in", "into"}  # "written in Python" names the medium


@dataclass(frozen=True)
class Table:
    passive: frozenset[str]
    gerund: frozenset[str]
    event: frozenset[str]
    suffixes: tuple[str, ...]


def load(rule: dict) -> Table:
    data = tomllib.loads(resources.files("proseclean.data").joinpath("actors.toml").read_text())
    allow = set(rule.get("allow", []))

    def merged(key: str) -> frozenset[str]:
        return frozenset(data[key] + rule.get(key, [])) - allow

    return Table(merged("passive"), merged("gerund"), merged("event"), tuple(data["suffixes"]))


def check(doc: Doc, seg: Segment, table: Table) -> Iterator[Hit]:
    for tok in doc:
        found = _passive(tok, table) or _gerund(tok, table) or _event(tok, table)
        if found:
            yield Hit(tok, *found)


def _passive(tok: Token, table: Table) -> tuple[str, dict] | None:
    """ "what gets noticed", "the depths are written", "knots laid down through experience" """
    phrase = _verb_phrase(tok, table.passive) if _agentless(tok) and not _medium(tok) else None
    if phrase is None:
        return None
    return f'"{tok.text}" is passive with no one doing it; name who does it, as in "you {phrase}"', {"kind": "passive", "verb": phrase}


def _agentless(tok: Token) -> bool:
    """A passive participle with no "by" phrase, in a clause or after a noun."""
    if tok.tag_ != "VBN" or any(k.dep_ == "agent" for k in tok.children):
        return False
    return tok.dep_ == "acl" or any(k.dep_ in _PASSIVE_MARKS for k in tok.children)


def _medium(tok: Token) -> bool:
    """ "written in a restricted logic", "values written into the test" """
    return tok.lemma_.lower() == "write" and any(k.dep_ == "prep" and k.lower_ in _MEDIUM for k in tok.children)


def _verb_phrase(tok: Token, verbs: frozenset[str]) -> str | None:
    """The lemma, or the lemma and its particle ("lay down"), when the list has it."""
    lemma = tok.lemma_.lower()
    particles = [f"{lemma} {k.lower_}" for k in tok.children if k.dep_ in _PARTICLES]
    return next((p for p in particles if p in verbs), lemma if lemma in verbs else None)


def _gerund(tok: Token, table: Table) -> tuple[str, dict] | None:
    """ "the layers may need peeling" """
    lemma = tok.lemma_.lower()
    if tok.pos_ != "VERB" or lemma not in table.gerund:
        return None
    ger = next((k for k in tok.children if k.dep_ == "xcomp" and k.tag_ == "VBG"), None)
    if ger is None or ger.lemma_.lower() not in table.passive:
        return None
    message = f'"{tok.text} {ger.text}" leaves out who does the {ger.text}; say who {lemma}s to {ger.lemma_.lower()}'
    return message, {"kind": "gerund", "verb": lemma}


def _event(tok: Token, table: Table) -> tuple[str, dict] | None:
    """ "accretion happens at every depth" """
    phrase = _event_phrase(tok)
    subj = next((k for k in tok.children if k.dep_ in _SUBJECTS), None) if phrase in table.event else None
    verb = _nominalized(subj, table.suffixes) if subj is not None else None
    if verb is None:
        return None
    message = f'"{subj.text} {tok.text}" leaves out who does the {subj.text.lower()}; name the actor and use the verb, as in "people {verb}"'
    return message, {"kind": "event", "verb": phrase, "noun": subj.lemma_.lower()}


def _event_phrase(tok: Token) -> str:
    lemma = tok.lemma_.lower()
    objects = {k.lemma_.lower() for k in tok.children if k.dep_ == "dobj"}
    return f"{lemma} place" if lemma == "take" and "place" in objects else lemma


def _nominalized(subj: Token, suffixes: tuple[str, ...]) -> str | None:
    """The verb a subject noun is made from: "accrete" for "accretion", "learn" for "learning"."""
    if subj.tag_ == "VBG":
        return subj.lemma_.lower()
    lemma = subj.lemma_.lower()
    suffix = next((s for s in suffixes if lemma.endswith(s)), None)
    if subj.pos_ != "NOUN" or suffix is None or _named_event(subj, suffix):
        return None
    return _verb_of(lemma, suffix)


def _named_event(subj: Token, suffix: str) -> bool:
    """ "The meeting happens at noon" names one event; "learning occurs" hides who learns."""
    return suffix == "ing" and any(k.dep_ == "det" for k in subj.children)


@lru_cache(maxsize=None)
def _verb_of(noun: str, suffix: str) -> str | None:
    """The verb WordNet derives the noun from, or the noun less its ending when
    WordNet has that as a verb: "accrete", "reflect", "learn"."""
    stem = noun[: -len("ion" if suffix.endswith("ion") else suffix)]
    return _derived_verb(noun) or next((v for v in (stem, stem + "e") if wn.synsets(v, pos=wn.VERB)), None)


def _derived_verb(noun: str) -> str | None:
    """The verb WordNet links the noun to, sharing its first letters."""
    forms = [d for lem in wn.lemmas(noun, pos=wn.NOUN) for d in lem.derivationally_related_forms()]
    return next((d.name() for d in forms if d.synset().pos() == "v" and d.name()[:4] == noun[:4]), None)
