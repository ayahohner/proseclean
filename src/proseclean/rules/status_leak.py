"""status-leak: project status in prose meant to hold without it, such as
"mapped with Inner Graph (forthcoming)" or "the sensorimotor depth is in
development".

Flags the phrases in ``PHRASES``, a bare "is written" or "are written" with
nothing after it ("the conceptual depths are written"), and the names of the
project's own products listed in ``names``. A status dates the text and asks
the reader to care about the project's plans; say what exists now, or cut it.
"""

from __future__ import annotations

import re
from collections.abc import Iterator

from spacy.tokens import Doc, Token

from ..findings import Hit
from ..markdown import Segment

NAME = "status-leak"

CONTEXT = 0

PHRASES = (
    "forthcoming", "in development", "coming soon", "TBD", "TBA", "TODO", "work in progress",
    "under construction", "not yet written", "to be written", "not yet available",
)
_BARE = {"nsubjpass", "auxpass", "punct", "neg", "advmod"}


def compile_rule(rule: dict) -> tuple[re.Pattern | None, re.Pattern | None]:
    """Patterns for the status phrases, case-insensitive, and the product names, exact."""
    phrases = [*PHRASES, *rule.get("phrases", [])]
    names = rule.get("names", [])
    return _words(phrases, re.IGNORECASE), _words(names, 0)


def _words(items: list[str], flags: int) -> re.Pattern | None:
    alternatives = "|".join(re.escape(i) for i in sorted(items, key=len, reverse=True))
    return re.compile(rf"\b(?:{alternatives})\b", flags) if items else None


def check(doc: Doc, seg: Segment, phrases: re.Pattern | None, names: re.Pattern | None) -> Iterator[Hit]:
    for m in phrases.finditer(doc.text) if phrases else ():
        yield Hit(_token(doc, m), f'"{m.group(0)}" reports the project\'s status, which dates the text; say what exists now, or cut it', {"phrase": m.group(0)})
    for m in names.finditer(doc.text) if names else ():
        yield Hit(_token(doc, m), f'"{m.group(0)}" names the project\'s own product; describe what the reader can do now, or cut it', {"name": m.group(0)})
    for tok in doc:
        aux = _bare_written(tok)
        if aux:
            yield Hit(tok, f'"{aux} {tok.text}" with nothing after it reports what is finished; say what the reader can read now', {"phrase": f"{aux} written"})


def _token(doc: Doc, m: re.Match) -> Token:
    return doc.char_span(m.start(), m.end(), alignment_mode="expand")[0]


def _bare_written(tok: Token) -> str | None:
    """The auxiliary of a bare "are written", as in "The conceptual depths are
    written.", but not of "written in Python", "written by two authors", or
    "how it is written"."""
    if tok.lemma_.lower() != "write" or tok.tag_ != "VBN" or not all(k.dep_ in _BARE and k.tag_ != "WRB" for k in tok.children):
        return None
    return next((k.text for k in tok.children if k.dep_ == "auxpass"), None)
