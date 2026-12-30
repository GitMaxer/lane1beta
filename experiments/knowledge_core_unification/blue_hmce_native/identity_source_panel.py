"""Prospective explicit-tag homonym/alias native fixture.

Tags are actually present in source UTF8 bytes, not source IDs or teacher
outputs. Two objects can have the same literal name and same observed
properties; hidden supervised badge/signal answers differentiate learned
relations. Held sources use explicit same-tag aliases and novel partner pairs.
This is source-qualified identity authority, not autonomous resolution.
"""
from __future__ import annotations
from dataclasses import dataclass
import re
from source_panel import Source,ByteSpan,ROLES,FACETS,schedule

SEED=3407
TAGS=("r7","r9","s8","s2")
NAMES=("Mira","Mira","Nora","Nora")
ALIASES=("Myra","Mila","Norah","Nola")
BADGES=("amber","pink","silver","gold")
SIGNALS=("fox","owl","horse","tiger")
PROPERTIES=((4,"metal","smooth"),(4,"metal","smooth"),(8,"wood","rough"),(8,"wood","rough"))
TRAIN_PAIRS=((0,1),(2,3))
HELD_PAIRS=((0,2),(1,3))

@dataclass(frozen=True)
class TaggedParticipant:
    tag:ByteSpan
    identity:ByteSpan
    measurement:ByteSpan
    kind:ByteSpan
    texture:ByteSpan
    role_marker:ByteSpan
    grammatical_role:str

@dataclass(frozen=True)
class TaggedFrame:
    raw:bytes
    participants:tuple[TaggedParticipant,TaggedParticipant]
    situation:ByteSpan
    question:ByteSpan
    query_marker:ByteSpan
    path:tuple[ByteSpan,...]
    template:int

def _span(m,name):return ByteSpan(*m.span(name))
def _entity(prefix):
    return rb"entity\[(?P<%s_tag>[a-z0-9]{2,8})\] name\[(?P<%s_id>[A-Z][a-z]{1,15})\] mass (?P<%s_mass>[0-9]{1,2}) tags (?P<%s_kind>[a-z]{2,16}) (?P<%s_texture>[a-z]{2,16})"%((prefix,)*5)
_S,_R=_entity(b"s"),_entity(b"r")
_Q0=rb"(?P<query>Report the (?P<qmark>sender|recipient) (?:badge color|signal animal)\.)"
_Q1=rb"(?P<query>Name the (?P<qmark>sender|recipient) (?:badge color|signal animal)\.)"
_Q2=rb"(?P<query>Identify the (?P<qmark>sender|recipient) (?:badge color|signal animal)\.)"
_PATTERNS=(
    re.compile(rb"(?P<context>Dawn) file: "+_S+rb" (?P<s_role>sent) a parcel (?P<r_role>to) "+_R+rb"\. "+_Q0),
    re.compile(rb"(?P<context>Noon) file: "+_R+rb" (?P<r_role>received) a parcel (?P<s_role>from) "+_S+rb"\. "+_Q1),
    re.compile(rb"(?P<context>Night) file: parcel (?P<s_role>from) "+_S+rb" (?P<r_role>reached) "+_R+rb"\. "+_Q2),
)
def parse(raw):
    if type(raw)is not bytes:raise TypeError("source bytes")
    for template,p in enumerate(_PATTERNS):
        m=p.fullmatch(raw)
        if m is None:continue
        def participant(prefix,role):
            return TaggedParticipant(*(_span(m,prefix+"_"+s)for s in("tag","id","mass","kind","texture","role")),grammatical_role=role)
        a,b=participant("s","sender"),participant("r","recipient")
        if a.tag.resolve(raw)==b.tag.resolve(raw):return None
        if any(not(0<=int(x.measurement.resolve(raw))<=20)for x in(a,b)):return None
        # Tag excluded from path/context and ordinary literal identity axis.
        path=tuple(sorted((a.identity,a.role_marker,b.identity,b.role_marker,_span(m,"qmark")),key=lambda s:s.start))
        return TaggedFrame(raw,(a,b),_span(m,"context"),_span(m,"query"),_span(m,"qmark"),path,template)
    return None

def obj(i,alias=False):
    mass,kind,texture=PROPERTIES[i]
    return f"entity[{TAGS[i]}] name[{(ALIASES if alias else NAMES)[i]}] mass {mass} tags {kind} {texture}"

def source_event(key,split,phase,template,si,ri,asked):
    s,r=obj(si,split=="heldout"),obj(ri,split=="heldout")
    if phase not in FACETS or asked not in ROLES:raise ValueError("fixed fixture")
    query="badge color"if phase=="A"else"signal animal"
    if template==0:raw=f"Dawn file: {s} sent a parcel to {r}. Report the {asked} {query}."
    elif template==1:raw=f"Noon file: {r} received a parcel from {s}. Name the {asked} {query}."
    elif template==2:raw=f"Night file: parcel from {s} reached {r}. Identify the {asked} {query}."
    else:raise ValueError("fixed template")
    raw=raw.encode();assert parse(raw)is not None
    return Source(key,0,raw,split,phase,template)

def sources(phase):
    out=[]
    for split,pairs,templates in (("train",TRAIN_PAIRS,(0,1)),("heldout",HELD_PAIRS,(2,))):
        for i,pair in enumerate(pairs):
            for orientation in (0,1):
                g,r=pair if orientation==0 else pair[::-1]
                for role in ROLES:
                    for template in templates:
                        key=f"{phase}-{split}-{i}-{orientation}-{role}-{template}"
                        out.append(source_event(key,split,phase,template,g,r,role))
    assert len(out)==24 and len({x.raw for x in out})==24
    return tuple(out)

def teacher_inventory(phase):
    labels=BADGES if phase=="A"else SIGNALS
    out={}
    for split,pairs,templates in (("train",TRAIN_PAIRS,(0,1)),("heldout",HELD_PAIRS,(2,))):
        for i,pair in enumerate(pairs):
            for orient in (0,1):
                p=pair if orient==0 else pair[::-1]
                for ri,role in enumerate(ROLES):
                    for template in templates:
                        out[f"{phase}-{split}-{i}-{orient}-{role}-{template}"]=labels[p[ri]]
    return out

def negatives():
    p=(
      b"Dawn file: name[Mira] mass 4 tags metal smooth sent a parcel to name[Mira] mass 4 tags metal smooth. Report the sender badge color.",
      f"Dawn file: {obj(0)} sent a parcel to {obj(0)}. Report the sender badge color.".encode(),
      f"Dawn file: {obj(0)} or {obj(1)} sent a parcel to {obj(2)}. Report the sender badge color.".encode(),
    )
    out=tuple(Source(f"negative-{i}",0,x,"negative","N",-1)for i,x in enumerate(p))
    assert all(parse(s.raw)is None for s in out)
    return out

def fit_partition(phase):
    train=[x for x in sources(phase)if x.split=="train"]
    cal={x.source_id for i,x in enumerate(train)if i in(0,5,10,15)}
    return tuple((x,"cal"if x.source_id in cal else"fit")for x in train)
