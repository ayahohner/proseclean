from __future__ import annotations

from functools import partial
from pathlib import Path

from spacy.tokens import Span

from .config import Config
from .findings import Finding, Hit
from .lexicon import Lexicon
from .markdown import Segment, segments
from .nlp import parse
from .rules import (
    ambiguous_pronouns, constructions, first_mention, literal_verbs, metaphorical_collective, missing_actor, phrasal_verbs,
    serial_comma, status_leak,
)
from .verbs import VerbTable

MODULES = (literal_verbs, ambiguous_pronouns, serial_comma, phrasal_verbs, constructions, missing_actor, status_leak, first_mention, metaphorical_collective)
RULES = tuple(m.NAME for m in MODULES)


class Linter:
    def __init__(self, cfg: Config, cache_dir: Path | None = None, only: list[str] | None = None):
        self.cfg = cfg
        self.cache_dir = cache_dir
        self.context = {m.NAME: m.CONTEXT for m in MODULES}
        self.severity = {m.NAME: cfg.severity(m.NAME, getattr(m, "SEVERITY", "warning")) for m in MODULES}
        enabled = [r for r in RULES if self.severity[r] != "off" and (only is None or r in only)]
        makers = _makers(cfg)
        self.makers = {r: makers[r] for r in enabled}

    def lint(self, source: str, path: str) -> list[Finding]:
        segs = segments(source)
        docs = parse([s.text for s in segs], self.cache_dir)
        checks = {r: make() for r, make in self.makers.items()}  # fresh per file, for rules that remember earlier segments
        return [
            self._finding(path, seg, rule, hit)
            for seg, doc in zip(segs, docs)
            for rule, check in checks.items()
            if seg.enables(rule)
            for hit in check(doc, seg)
        ]

    def _finding(self, path: str, seg: Segment, rule: str, hit: Hit) -> Finding:
        tok = hit.token
        sent = tok.sent
        occurrence = sum(t.lower_ == tok.lower_ for t in sent if t.i <= tok.i)
        context = _preceding(sent, self.context[rule] if hit.context is None else hit.context)
        severity = hit.severity or self.severity[rule]
        return Finding(path, seg.line, rule, severity, hit.message, seg.restore(sent.text), seg.restore(context), tok.text, occurrence, hit.data)


def _makers(cfg: Config) -> dict:
    """For each rule, a function that returns its check for one file."""
    ratio = cfg.rule(ambiguous_pronouns.NAME).get("ratio", 0.95)
    lexicon = Lexicon(cfg.lexicon)
    verbs = VerbTable.load(cfg.verbs)
    phrasal = phrasal_verbs.load(cfg.phrasal)
    actors = missing_actor.load(cfg.rule(missing_actor.NAME))
    builtin_phrasings = constructions.phrasings()
    phrases, names = status_leak.compile_rule(cfg.rule(status_leak.NAME))
    added, allowed = metaphorical_collective.nouns(cfg.rule(metaphorical_collective.NAME))
    return {
        literal_verbs.NAME: lambda: partial(literal_verbs.check, lexicon=lexicon, verbs=verbs, allow=cfg.allow(literal_verbs.NAME), ratio=ratio),
        ambiguous_pronouns.NAME: lambda: partial(ambiguous_pronouns.check, ratio=ratio, lexicon=lexicon, verbs=verbs),
        serial_comma.NAME: lambda: partial(serial_comma.check, allow=cfg.rule(serial_comma.NAME).get("allow", [])),
        phrasal_verbs.NAME: lambda: partial(phrasal_verbs.check, table=phrasal, allow=cfg.rule(phrasal_verbs.NAME).get("allow", [])),
        constructions.NAME: lambda: partial(constructions.check, allow=cfg.rule(constructions.NAME).get("allow", []), patterns=builtin_phrasings + cfg.constructions),
        missing_actor.NAME: lambda: partial(missing_actor.check, table=actors),
        status_leak.NAME: lambda: partial(status_leak.check, phrases=phrases, names=names),
        first_mention.NAME: lambda: partial(first_mention.check, seen=set()),
        metaphorical_collective.NAME: lambda: partial(metaphorical_collective.check, added=added, allowed=allowed),
    }


def _preceding(sent: Span, n: int) -> str:
    """The text of the ``n`` sentences before ``sent`` in its paragraph."""
    sents = list(sent.doc.sents)
    i = next(j for j, s in enumerate(sents) if s.start == sent.start)
    return " ".join(s.text for s in sents[max(0, i - n) : i])
