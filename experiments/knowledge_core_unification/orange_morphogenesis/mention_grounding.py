"""Durable derived identity-span evidence on the SAME ExperienceCore.

A mention's meaning is not assigned by string similarity or syntax. A
declared external sensor observation binds an exact numeric span to one
role of an actual current Atlas receipt. The identity is read from the
source, not supplied by the parser. Distinct source groups must confirm
the binding; conflicting identities remain unresolved. No fact writes
are exposed. Historical registry contains only receipts and cue codes.
"""
from __future__ import annotations
from dataclasses import dataclass
from hashlib import sha256
import numpy as np
from ..global_merge.experience_core import ExperienceCore
from ..hkb.body import _receipt
from ..hkb.contract import Query,decode,encode,require
from .predicate_grounding import fingerprint,code,TABLE
from .predicate_span import SpanGrammar,Parse
from .core_role_gate import CoreGrounding

LIMIT=4<<20
MAX_BINDINGS=8192


@dataclass(frozen=True)
class ObservedMention:
    receipt: tuple
    role_index: int
    views: tuple

    def __post_init__(self):
        require(type(self.receipt)is tuple and len(self.receipt)==5
                and type(self.role_index)is int and self.role_index in (0,1),
                "exact external mention receipt and role")
        fingerprint(self.views)
        object.__setattr__(self,"views",tuple(tuple(map(float,row)) for row in np.asarray(self.views,dtype="<f4")))


@dataclass(frozen=True)
class Binding:
    receipt: tuple
    role_index: int
    identity: str
    lexical: str
    code: bytes


@dataclass(frozen=True)
class Resolve:
    status: str
    identity: str|None=None
    receipts: tuple=()
    execution_permitted: bool=False


def _payload(width,seed,bindings):
    rows=[(b.receipt,b.role_index,b.identity,b.lexical,b.code.hex()) for b in sorted(
        bindings,key=lambda b:(b.receipt[0],b.receipt[1],b.role_index))]
    return dict(version="orange.mention-bindings.v1",width=width,seed=seed,rows=rows)


class Ledger:
    def __init__(self,core,*,width=256,seed=18131):
        require(type(core)is ExperienceCore and width in (256,512)
                and type(seed)is int and 0<=seed<2**32,"current shared source owner")
        self.core=core;self.width=width;self.seed=seed;self._bindings={}
        self._generation=None;self._body=None
        self._refresh()

    def _refresh(self):
        gen=self.core.digest()
        if gen!=self._generation:
            _,b=self.core.views()
            require(self.core.digest()==gen,"source changed during mention view")
            self._body=b;self._generation=gen

    def snapshot(self):
        d=_payload(self.width,self.seed,self._bindings.values())
        raw=encode(dict(payload=d,sha256=sha256(encode(d)).hexdigest()))
        require(len(raw)<=LIMIT,"mention archive budget")
        return raw

    def digest(self):return sha256(self.snapshot()).hexdigest()

    @classmethod
    def restore(cls,core,raw,*,expected_digest):
        # The source receipt proves a role/identity, not this numeric cue.
        # The caller must retain the approved live ledger digest separately.
        # Neither the archive nor a matching self-hash authenticates meaning.
        require(type(raw)is bytes and 0<len(raw)<=LIMIT
                and type(expected_digest)is str and len(expected_digest)==64
                and sha256(raw).hexdigest()==expected_digest,
                "trusted mention archive digest mismatch")
        d=decode(raw,LIMIT);p=d["payload"]
        require(d["sha256"]==sha256(encode(p)).hexdigest()
                and p["version"]=="orange.mention-bindings.v1","invalid mention archive")
        out=cls(core,width=p["width"],seed=p["seed"])
        require(type(p["rows"])is list and len(p["rows"])<=MAX_BINDINGS,"binding cap")
        history={_receipt(e.pin):e.record for e in out._body._atlas._history}
        # Historical HKB raw packet is the role/identity authority; an old
        # receipt may stay archived but cannot qualify a current read.
        for receipt,role,identity,lexical,packed in p["rows"]:
            receipt=tuple(receipt)
            record=history.get(receipt)
            require(record is not None and type(role)is int and role in (0,1)
                    and type(lexical)is str and len(lexical)==64
                    and all(c in "0123456789abcdef" for c in lexical),"unwitnessed archived binding")
            row=decode(record.raw)
            require((row["left"],row["right"])[role]==identity,"historical identity mismatch")
            data=bytes.fromhex(packed)
            require(len(data)==out.width//8,"packed code width")
            key=(receipt[0],receipt[1],role)
            require(key not in out._bindings,"duplicate archived role receipt")
            out._bindings[key]=Binding(receipt,role,identity,lexical,data)
        require(out.snapshot()==raw,"noncanonical mention archive")
        return out

    def observe(self,observations,*,expected_digest,expected_generation):
        """One atomic derived-index write; source observations already exist."""
        self._refresh()
        require(self.digest()==expected_digest and self._generation==expected_generation,
                "stale mention index or source owner")
        require(type(observations)is tuple and 0<len(observations)<=256,"bounded observations")
        stage=dict(self._bindings)
        for o in observations:
            require(type(o)is ObservedMention,"observed mention required")
            p=o.receipt;e=self._body._active.get(p[0])
            require(e is not None and _receipt(e[0])==p,"stale/foreign mention source")
            identity=(e[1].left,e[1].right)[o.role_index]
            binding=Binding(p,o.role_index,identity,fingerprint(o.views),code(o.views,self.width,self.seed))
            key=(p[0],p[1],o.role_index)
            prior=stage.get(key)
            require(prior is None or prior==binding,"same source role cannot buy another lexical binding")
            stage[key]=binding
        require(len(stage)<=MAX_BINDINGS and self.core.digest()==expected_generation
                and self.digest()==expected_digest,"stale publication or binding cap")
        self._bindings=stage
        return self.digest()

    def resolve(self,views,*,flat=False):
        self._refresh();gen=self._generation;stamp=self.digest()
        lex=fingerprint(views)
        active=[]
        for b in self._bindings.values():
            e=self._body._active.get(b.receipt[0])
            if e is not None and _receipt(e[0])==b.receipt:
                active.append(b)
        if flat:
            matches=[b for b in active if b.lexical==lex]
        elif not active:
            matches=[]
        else:
            v=np.frombuffer(code(views,self.width,self.seed),dtype=np.uint8)
            a=np.frombuffer(b"".join(b.code for b in active),dtype=np.uint8).reshape(len(active),-1)
            dist=TABLE[a^v].sum(1);best=int(dist.min())
            matches=[b for b,d in zip(active,dist,strict=True) if d==best and b.lexical==lex]
        require(self.core.digest()==gen and self.digest()==stamp,"generation changed during identity resolve")
        identities={b.identity for b in matches}
        if not identities:return Resolve("unknown")
        if len(identities)!=1:return Resolve("conflict")
        pins=tuple(sorted({b.receipt for b in matches}))
        if len({p[2] for p in pins})<2:return Resolve("insufficient_evidence",receipts=pins)
        return Resolve("grounded",next(iter(identities)),pins)


@dataclass(frozen=True)
class SpanRead:
    generation: str
    status: str
    parse: Parse
    mentions: tuple
    trajectory: object=None
    execution_permitted: bool=False


def read(core,parser,predicates,mentions,views,packet,view64,program,path,*,clause=0):
    """Shared end-to-end gate: grounded roles then independently typed fact read."""
    require(type(core)is ExperienceCore and type(parser)is SpanGrammar
            and type(predicates)is CoreGrounding and predicates.core is core
            and type(mentions)is Ledger and mentions.core is core
            and type(clause)is int and clause in (0,1),"one shared source owner")
    gen=core.digest();stamp=mentions.digest()
    parsed=parser.parse(predicates,views)
    bound=()
    def finish(status,result=None):
        require(core.digest()==gen and mentions.digest()==stamp,"source changed during span read")
        return SpanRead(gen,status,parsed,bound,result)
    if parsed.status!="candidate":return finish(parsed.status)
    spans=parsed.clauses[clause].role_spans
    bound=tuple(mentions.resolve(views[a:b]) for a,b in spans)
    if any(w.status!="grounded" for w in bound):return finish("mention_unqualified")
    q=Query.parse(packet)
    if len(q.orientations)!=1:return finish("ambiguous_orientation")
    o=q.orientations[0];b=predicates.body
    roles=b.roles.get(o.predicate)
    if roles is None or (o.from_role,o.to_role) not in (roles,roles[::-1]):
        return finish("unknown_orientation")
    i=roles.index(o.from_role)
    if o.identity!=bound[i].identity:return finish("role_identity_mismatch")
    # Independent HKB current fact requires the other resolved role and
    # actual event witness. Grammar does NOT supply predicate identity or fact.
    f=b.read(packet)
    if f.status!="observed" or f.identity!=bound[1-i].identity:
        return finish("unqualified_event")
    active=[b._active[p[0]][1] for p in f.pins if p[0] in b._active]
    if not active or any((row.left,row.right)!=(bound[0].identity,bound[1].identity)
                         or row.present!=(parsed.clauses[clause].polarity>0) for row in active):
        return finish("polarity_or_role_mismatch")
    result=core.read(packet,view64,program,path,predicates=predicates.predicates,
                     width=predicates.width,seed=predicates.seed)
    return finish(result.status,result)
