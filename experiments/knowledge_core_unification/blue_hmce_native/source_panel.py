"""Prospective literal-source panel for HMCE×UKC native causal tests.

The source parser is a deliberately bounded, grammar-supplied sensor front end,
not an autonomously learned parser. It extracts BOTH participant records and
literal question/context spans, never selects the requested answer. Teacher
inventory lives in a separate function used only by native train/evaluation.
"""
from __future__ import annotations
from dataclasses import dataclass
import hashlib
import re
from typing import Optional

SEED = 3371
IDENTITIES = ("Clara", "Oscar", "Diana", "Felix")
IDENTITY_IDS = (27443, 15694, 25752, 29721)
BADGES = ("amber", "pink", "silver", "gold")
# Values observed in the literal input; these are not learned answer labels.
ATTRS = {
    "Clara": (3, "metal", "smooth"),
    "Oscar": (7, "wood", "rough"),
    "Diana": (5, "stone", "smooth"),
    "Felix": (9, "cloth", "rough"),
}
TRAIN_PAIRS = ((0, 1), (2, 3))
HELD_PAIRS = ((0, 2), (1, 3))
ROLES = ("sender", "recipient")
FACETS = ("A", "B")
@dataclass(frozen=True)
class ByteSpan:
    start: int
    end: int
    def resolve(self, raw: bytes) -> bytes:
        if not (0 <= self.start < self.end <= len(raw)):
            raise ValueError("invalid literal span")
        return raw[self.start:self.end]

@dataclass(frozen=True)
class Participant:
    identity: ByteSpan
    measurement: ByteSpan
    kind: ByteSpan
    texture: ByteSpan
    role_marker: ByteSpan
    grammatical_role: str

@dataclass(frozen=True)
class SourceFrame:
    raw: bytes
    participants: tuple[Participant, Participant]
    situation: ByteSpan
    question: ByteSpan
    query_marker: ByteSpan
    path: tuple[ByteSpan, ...]
    template: int

@dataclass(frozen=True)
class Source:
    source_id: str
    revision: int
    raw: bytes
    split: str
    phase: str
    template: int
    @property
    def prompt(self): return self.raw.decode("utf-8", "strict")
    @property
    def digest(self): return hashlib.sha256(self.raw).hexdigest()

def _span(m, name):
    return ByteSpan(*m.span(name))

def _entity(prefix):
    return rb"(?P<%s_id>[A-Z][a-z]{1,15}) mass (?P<%s_mass>[0-9]{1,2}) tags (?P<%s_kind>[a-z]{2,16}) (?P<%s_texture>[a-z]{2,16})" % ((prefix,)*4)
_S, _R = _entity(b"s"), _entity(b"r")
_QUESTION = (
    rb"(?P<query>(?P<qmark>Who sent|Who received) the parcel\?|Report the (?P<qmark_b>sender|recipient) badge color\.)",
    rb"(?P<query>Name the (?P<qmark>sender|recipient)(?: badge color)?\.)",
    rb"(?P<query>Identify the (?P<qmark>sender|recipient)(?: badge color)?\.)",
)
_PATTERNS = (
    re.compile(rb"(?P<context>Dawn) file: " + _S + rb" (?P<s_role>sent) a parcel (?P<r_role>to) " + _R + rb"\. " + _QUESTION[0]),
    re.compile(rb"(?P<context>Noon) file: " + _R + rb" (?P<r_role>received) a parcel (?P<s_role>from) " + _S + rb"\. " + _QUESTION[1]),
    re.compile(rb"(?P<context>Night) file: parcel (?P<s_role>from) " + _S + rb" (?P<r_role>reached) " + _R + rb"\. " + _QUESTION[2]),
)
def parse(raw: bytes) -> Optional[SourceFrame]:
    """Fail closed on unknown grammar; output only spans and both roles."""
    if type(raw) is not bytes:
        raise TypeError("source bytes required")
    for template, pat in enumerate(_PATTERNS):
        m = pat.fullmatch(raw)
        if m is None:
            continue
        def pfx(p, role):
            return Participant(*(_span(m, p+"_"+s) for s in ("id","mass","kind","texture","role")), grammatical_role=role)
        sender, receiver = pfx("s","sender"), pfx("r","recipient")
        if sender.identity.resolve(raw) == receiver.identity.resolve(raw):
            return None
        if any(not (0 <= int(p.measurement.resolve(raw)) <= 20) for p in (sender,receiver)):
            return None
        qm = "qmark" if m.group("qmark") is not None else "qmark_b"
        path = tuple(sorted((sender.identity,sender.role_marker,receiver.identity,receiver.role_marker,_span(m,qm)), key=lambda s:s.start))
        return SourceFrame(raw,(sender,receiver),_span(m,"context"),_span(m,"query"),_span(m,qm),path,template)
    return None

def _literal_object(name):
    mass, kind, texture = ATTRS[name]
    return f"{name} mass {mass} tags {kind} {texture}"

def source_event(key, split, phase, template, sender, recipient, asked):
    if phase not in FACETS or asked not in ROLES or template not in (0,1,2):
        raise ValueError("fixed source inventory")
    s,r = _literal_object(sender),_literal_object(recipient)
    if template == 0:
        body=f"Dawn file: {s} sent a parcel to {r}."
        question=(f"Who {'sent' if asked=='sender' else 'received'} the parcel?" if phase=="A" else f"Report the {asked} badge color.")
    elif template == 1:
        body=f"Noon file: {r} received a parcel from {s}."
        question=f"Name the {asked}{' badge color' if phase=='B' else ''}."
    else:
        body=f"Night file: parcel from {s} reached {r}."
        question=f"Identify the {asked}{' badge color' if phase=='B' else ''}."
    raw=(body+" "+question).encode()
    if parse(raw) is None:
        raise ValueError("unparsed declared literal source")
    return Source(key,0,raw,split,phase,template)

def sources(phase):
    out=[]
    for split,pairs,templates in (("train",TRAIN_PAIRS,(0,1)),("heldout",HELD_PAIRS,(2,))):
        for i,pair in enumerate(pairs):
            for orientation in (0,1):
                g,r = pair if orientation==0 else pair[::-1]
                for role in ROLES:
                    for template in templates:
                        key=f"{phase}-{split}-{i}-{orientation}-{role}-{template}"
                        out.append(source_event(key,split,phase,template,IDENTITIES[g],IDENTITIES[r],role))
    if len(out)!=24 or len({s.raw for s in out})!=24:
        raise ValueError("fixed 24-source phase")
    return tuple(out)

def teacher_inventory(phase):
    """Separate supervised truth, intentionally never called by parse/geometry."""
    if phase not in FACETS:
        raise ValueError("phase")
    result={}
    labels=IDENTITIES if phase=="A" else BADGES
    for split,pairs,templates in (("train",TRAIN_PAIRS,(0,1)),("heldout",HELD_PAIRS,(2,))):
        for i,pair in enumerate(pairs):
            for orientation in (0,1):
                p=pair if orientation==0 else pair[::-1]
                for ri,role in enumerate(ROLES):
                    for template in templates:
                        result[f"{phase}-{split}-{i}-{orientation}-{role}-{template}"]=labels[p[ri]]
    return result

def negatives():
    # Unsupported, ambiguity, contradictory clauses; no true answer labels.
    raw=(
      b"A quiet file lies here. Name the sender.",
      b"Dawn file: Clara mass 3 tags metal smooth or Oscar mass 7 tags wood rough sent a parcel to Diana mass 5 tags stone smooth. Who sent the parcel?",
      b"Dawn file: Clara mass 3 tags metal smooth sent a parcel to Oscar mass 7 tags wood rough. Actually Diana sent it. Who sent the parcel?",
    )
    out=tuple(Source(f"negative-{i}",0,x,"negative","N",-1) for i,x in enumerate(raw))
    if any(parse(s.raw) is not None for s in out):
        raise ValueError("unsupported source gained grammar authority")
    return out

def schedule(rows, wave, repeats=2):
    train=[x for x in rows if x["split"]=="train"]
    if len(train)!=16 or repeats not in (1,2) or not (1<=wave<=6):
        raise ValueError("fixed source schedule")
    out=[train[(i+3*wave+5*j)%16] for j in range(repeats) for i in range(16)]
    if len(out)!=16*repeats or any(sum(y["key"]==x["key"] for y in out)!=repeats for x in train):
        raise ValueError("balanced exact schedule")
    return out

def fit_partition(phase):
    """Fit/cal partition by sources; none of held/new-phase outside exposure."""
    train=[s for s in sources(phase) if s.split=="train"]
    # Grammar templates mixed in fit and calibration; each pair/role represented.
    cal={s.source_id for i,s in enumerate(train) if i in (0,5,10,15)}
    assert len(cal)==4
    return tuple((s,"cal" if s.source_id in cal else "fit") for s in train)
