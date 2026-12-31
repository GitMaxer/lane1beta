"""Predicate-first source-qualified role span candidates.

Removes the repeated-single-token-mention assumption of M07–M10. A known
predicate span is located via exact observed numeric-view fingerprints as
a shortlist, then qualified by the current HDC lexical candidate + HKB M.
Learned ordered anonymous operator signatures match around this anchored
span; outside intervals are *candidate* mentions, not established entities.
A separate observed span witness must confirm the complete intervals.
"""
from __future__ import annotations
from dataclasses import dataclass
from collections import defaultdict
from hashlib import sha256
from ..hkb.contract import encode,require
from .scope_operator import Example,Model,_fingerprints
from .predicate_grounding import Owner,fingerprint

MAX_PREDICATE_TOKENS=12
MAX_PARTICIPANT_TOKENS=16


@dataclass(frozen=True)
class Clause:
    clause: tuple
    predicate: tuple
    predicate_identity: str
    operator: tuple
    role_spans: tuple
    orientation: int
    polarity: int
    witnesses: tuple


@dataclass(frozen=True)
class Parse:
    status: str
    clauses: tuple=()
    memory: str|None=None
    manifest: str|None=None
    execution_permitted: bool=False


def _manifest(owner):
    entries=tuple((e.identity,e.lexical,e.code.hex(),e.pins) for _,e in sorted(owner.entries.items()))
    return sha256(encode([entries,sorted(owner.source_bindings.items())])).hexdigest()


@dataclass(frozen=True)
class SpanGrammar:
    grammar: Model
    terminals: frozenset

    @classmethod
    def learn(cls,grammar,train,*,min_groups=6):
        require(type(grammar)is Model and grammar.mode=="slots"
                and type(min_groups)is int and min_groups>=3,"qualified anonymous-slot grammar")
        support=defaultdict(set)
        for r in train:
            require(type(r)is Example,"observed orientation example")
            if -1 not in r.orientations:
                fp=_fingerprints(r.views)
                support[fp[-1]].add(r.group)
        terminal=frozenset(f for f,g in support.items() if len(g)>=min_groups
                           and f in grammar.common and f not in grammar.separators)
        require(bool(terminal) and len(terminal)<=4,"ambiguous terminal inventory")
        return cls(grammar,terminal)

    def parse(self,owner,views,*,flat=False):
        require(isinstance(owner,Owner),"source-qualified predicate owner")
        m=owner.memory
        gen=m.generation;manifest=_manifest(owner)
        def finish(status,clauses=()):
            require(owner.memory.generation==gen and owner.memory.current()
                    and _manifest(owner)==manifest,"predicate generation changed")
            return Parse(status,clauses,gen,manifest)
        if not m.current() or not m.content_current():return Parse("stale")
        fp=_fingerprints(views)
        delimiters=[i for i,f in enumerate(fp) if f in self.grammar.separators]
        if len(delimiters)!=1 or fp[-1] not in self.terminals or any(f in self.terminals for f in fp[:-1]):
            return finish("scope_unknown")
        sep=delimiters[0]
        if sep<3 or len(fp)-sep<5:return finish("scope_unknown")
        clauses=[]
        # This is exact candidate enumeration using observed lexical fingerprints,
        # not a learned identity or an answer-bearing lexicon. HDC proof is
        # subsequently required from the M-backed candidate reader.
        lexical={e.lexical for e in owner.entries.values()}
        patterns=[]
        for signature,o in self.grammar.signatures:
            if signature.count("*")!=1:continue
            i=signature.index("*")
            patterns.append((signature[:i],signature[i+1:],o))
        for lo,hi in ((0,sep),(sep+1,len(fp)-1)):
            hits=[];qualified={}
            lexical_hits=[]
            for start in range(lo,hi):
                for end in range(start+1,min(hi,start+MAX_PREDICATE_TOKENS)+1):
                    if fingerprint(views[start:end]) in lexical:
                        lexical_hits.append((start,end))
            for start,end in lexical_hits:
                for pre,post,o in patterns:
                    left,right=start-len(pre),end+len(post)
                    if left<=lo or right>=hi:continue
                    if fp[left:start]!=pre or fp[end:right]!=post:continue
                    if left-lo>MAX_PARTICIPANT_TOKENS or hi-right>MAX_PARTICIPANT_TOKENS:continue
                    # A function landmark or another *known* predicate inside
                    # an anonymous participant is a conflict, not a name.
                    if any(f in self.grammar.common for f in fp[lo:left]+fp[right:hi]):continue
                    if any((lo<=x<y<=left or right<=x<y<=hi)
                           for x,y in lexical_hits if (x,y)!=(start,end)):
                        continue
                    if (start,end) not in qualified:
                        qualified[start,end]=owner.read(views[start:end],flat=flat)
                    q=qualified[start,end]
                    # Every syntactically plausible lexical hit participates
                    # in ambiguity, even if its affordance is unsupported.
                    spans=((lo,left),(right,hi))
                    if o%2:spans=spans[::-1]
                    hits.append((start,end,left,right,o,spans,q))
            if len(hits)!=1:
                return finish("ambiguous" if hits else "predicate_unknown")
            start,end,left,right,o,spans,q=hits[0]
            if q.status!="qualified":return finish("predicate_unqualified")
            clauses.append(Clause((lo,hi),(start,end),q.identity,(left,right),spans,o,
                                  -1 if o>=2 else 1,q.witnesses))
        return finish("candidate",tuple(clauses))


@dataclass(frozen=True)
class SpanWitness:
    """Declared independent observation of a complete participant interval."""
    span: tuple
    view_sha: str
    source_receipt: tuple|None=None


def verify_intervals(parsed,views,witnesses):
    """Check independent observed boundaries, not identity/source authority.

    Source receipt is verified later by the actual shared-core role gate.
    This gate deliberately cannot promote arbitrary input intervals to
    facts. It only rules out a parse contradicting the observed spans.
    """
    if type(parsed)is not Parse or parsed.status!="candidate":return False
    if type(witnesses)is not tuple or len(witnesses)!=len(parsed.clauses):return False
    for clause,pair in zip(parsed.clauses,witnesses,strict=True):
        if type(pair)is not tuple or len(pair)!=2:return False
        for span,w in zip(clause.role_spans,pair,strict=True):
            if type(w)is not SpanWitness or w.span!=span:return False
            if not (0<=span[0]<span[1]<=len(views)):return False
            if fingerprint(views[span[0]:span[1]])!=w.view_sha:return False
    return True
