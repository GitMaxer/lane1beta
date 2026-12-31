"""Detached grammar Θ + source-qualified predicate affordance M.

The grammar operator only proposes syntactic direction and polarity. A
separate observed predicate cue must retrieve a lexical candidate, a
current witness pair, AND actual distributed HKB content before admitting a
domain-specific role candidate. No inference can write a witness. Observed
lexical form binding is declared external; no universal semantic claim.
"""
from __future__ import annotations
from dataclasses import dataclass
from hashlib import sha256
import numpy as np

from ..hkb.body import KnowledgeBody,_receipt
from ..hkb.contract import Observation,Query,decode,encode,require
from ..hkb.bound_world import HOME,ROLES,read_packet
from ..hkb.joint import factual
from ..hkb.superposition import Memory,address,values
from ..hkb.revision_refresh import RevisionMemory
from .scope_operator import _fingerprints

FACET=8
TABLE=np.array([i.bit_count() for i in range(256)],dtype=np.uint8)


def _cue(x):
    v=np.asarray(x,dtype="<f4")
    require(v.ndim==2 and v.shape[1]==64 and 1<=len(v)<=32
            and np.isfinite(v).all() and np.max(np.abs(v))<=1e6
            and np.min(np.linalg.norm(v,axis=1))>1e-12,"bounded predicate view")
    return v


def fingerprint(x):
    v=_cue(x)
    return sha256(len(v).to_bytes(4,"little")+v.tobytes()).hexdigest()


def code(x,width,seed):
    """Fixed signed/permuted lift and position binding; no semantic values."""
    require(width in (256,512) and type(seed)is int and 0<=seed<2**32,"binding basis")
    v=_cue(x);acc=np.zeros(width)
    for i,row in enumerate(v):
        rng=np.random.default_rng(np.random.SeedSequence([seed,i]))
        lifted=np.tile(row/np.linalg.norm(row),width//64)
        acc+=lifted[rng.permutation(width)]*rng.choice((-1,1),size=width)
    return np.packbits(acc>=0).tobytes()


def query(identity):
    q=decode(read_packet(identity))
    q["orientations"][0]["predicate"]="affordance"
    return Query.parse(encode(q))


@dataclass(frozen=True)
class Entry:
    identity: str
    lexical: str
    code: bytes
    pins: tuple # current admitted factual receipts, no value


@dataclass(frozen=True)
class Candidate:
    status: str
    identity: str | None=None
    distance: int | None=None
    witnesses: tuple=()
    memory: str | None=None
    execution_permitted: bool=False


class Owner:
    """Single writer research owner; actual HKB evidence values live in M."""
    def __init__(self,identities,*,width=256,seed=17791):
        self.body=KnowledgeBody("predicate-affordance",[*identities,"sensor"],
                                {"affordance":ROLES})
        self.tracker=RevisionMemory(Memory.acquire(self.body,("affordance",),width=width,seed=seed))
        self.width=width;self.seed=seed
        self.entries={}
        self.source_bindings={}
    @property
    def memory(self):return self.tracker.memory

    def _commit_write(self,packet,expected_prior):
        change=self.tracker.write(packet,expected_prior=expected_prior)
        self.tracker.refresh()
        return change

    def _commit_revoke(self,receipt):
        change=self.tracker.revoke(receipt)
        self.tracker.refresh()
        return change

    def write(self,packet,cue,*,expected_prior=None):
        require(self.memory.current() and self.memory.content_current(),"current M required")
        row=Observation.parse(packet,self.body.parameters)
        require((row.scope,row.context,row.time)==HOME and row.predicate=="affordance"
                and row.right=="sensor" and row.present,"exact affordance observation scope")
        require(row.before==() and row.after_levels is not None
                and len(row.after)==1 and row.after[0][0]==FACET,
                "one explicitly observed affordance facet")
        lex=fingerprint(cue);encoded=code(cue,self.width,self.seed)
        prev=self.entries.get(row.left)
        require(prev is None or (prev.lexical==lex and prev.code==encoded),
                "predicate identity cannot change lexical binding")
        binding=self.source_bindings.get(row.source)
        require(binding is None or binding[:2]==(row.left,lex),"foreign source binding")
        require(not any(e.lexical==lex and e.identity!=row.left for e in self.entries.values()),
                "ambiguous exact lexical identity")
        # Source values are owned by the one HKB Atlas, not this directory.
        change=self._commit_write(packet,expected_prior)
        pins={p[0]:p for p in (prev.pins if prev else ())}
        pins[change.source]=change.receipt
        self.entries[row.left]=Entry(row.left,lex,encoded,tuple(pins[k] for k in sorted(pins)))
        self.source_bindings[row.source]=(row.left,lex,change.receipt[3])
        return change

    def revoke(self,receipt):
        require(self.memory.current() and self.memory.content_current(),"current M required")
        change=self._commit_revoke(receipt)
        # Keep historical candidate address; stale pin cannot qualify a read.
        return change

    def _qualify(self,e,dist,*,flat=False):
        if not self.memory.current() or not self.memory.content_current():
            return Candidate("stale")
        active=tuple(p for p in e.pins if p[0] in self.body._active
                     and _receipt(self.body._active[p[0]][0])==p)
        if any(self.source_bindings.get(p[0])!=(e.identity,e.lexical,p[3]) for p in active):
            return Candidate("foreign_binding",e.identity,dist,active,self.memory.generation)
        if len({p[2] for p in active})<2:
            return Candidate("insufficient_evidence",e.identity,dist,active,self.memory.generation)
        q=query(e.identity);f=factual(self.body,q)
        if f.evidence.status!="observed" or f.conflict_mask or f.insufficient_mask or not f.paired.rows:
            return Candidate("disputed",e.identity,dist,active,self.memory.generation)
        if not set(f.evidence.pins)<=set(active):
            return Candidate("foreign_evidence",e.identity,dist,active,self.memory.generation)
        if flat:
            field=f.paired
        else:
            status,field=self.memory.recover(address(q))
            if status!="recovered" or field is None or field.mask!=f.paired.mask or not np.allclose(
                    values(field),values(f.paired),rtol=0,atol=1e-8):
                return Candidate("interference",e.identity,dist,active,self.memory.generation)
        rows=field.rows
        if len(rows)!=1 or rows[0][0]!=FACET:
            return Candidate("unknown",e.identity,dist,active,self.memory.generation)
        p=rows[0][2]
        status="qualified" if p[2]>=1-1e-8 else "unsupported" if p[0]>=1-1e-8 else "uncertain"
        return Candidate(status,e.identity,dist,active,self.memory.generation)

    def read(self,cue,*,flat=False):
        if not self.memory.current() or not self.memory.content_current():
            return Candidate("stale")
        lex=fingerprint(cue)
        if not self.entries:return Candidate("unknown")
        if flat:
            matches=[e for e in self.entries.values() if e.lexical==lex]
            return self._qualify(matches[0],0,flat=True) if len(matches)==1 else Candidate("unknown")
        v=np.frombuffer(code(cue,self.width,self.seed),dtype=np.uint8)
        entries=tuple(self.entries[k] for k in sorted(self.entries))
        require(len(entries)<=4096,"lexical candidate budget")
        a=np.frombuffer(b"".join(e.code for e in entries),dtype=np.uint8).reshape(len(entries),-1)
        distances=TABLE[a^v].sum(1)
        d=int(distances.min())
        # Exact lexical-source receipt is independent of approximate HDC
        # geometry. Never promote the best unfamiliar code to known identity.
        matches=[e for e,dd in zip(entries,distances,strict=True) if dd==d and e.lexical==lex]
        return self._qualify(matches[0],d) if len(matches)==1 else Candidate("unknown",distance=d)


def predicate_cues(model,views):
    q=model.predict(views)
    if q.status!="candidate":return q,()
    fp=_fingerprints(views);ix=q.mentions;out=[]
    for a,b in ((ix[0],ix[1]),(ix[2],ix[3])):
        positions=[i for i in range(a+1,b) if fp[i] not in model.common]
        if not positions or positions!=list(range(positions[0],positions[-1]+1)):
            return q,()
        out.append(tuple(views[i] for i in positions))
    return q,tuple(out)


def grounded_predict(model,owner,views,*,flat=False):
    q,cues=predicate_cues(model,views)
    if not cues:return "unknown",q,()
    reads=tuple(owner.read(c,flat=flat) for c in cues)
    if not all(r.status=="qualified" for r in reads):return "unknown",q,reads
    # This still does not establish world identity or an actual event;
    # candidate role/polarity can guide independent factual interrogation.
    return "candidate",q,reads


@dataclass(frozen=True)
class GroundedFrame:
    status: str
    syntax: object
    evidence: tuple
    qualified_roles: tuple
    qualified_polarity: tuple
    execution_permitted: bool=False


def grounded_frame(model,owner,views,*,flat=False):
    """Keep syntactic hypothesis separate from qualified role proposal."""
    status,q,reads=grounded_predict(model,owner,views,flat=flat)
    return GroundedFrame(status,q,reads,q.role_indices if status=="candidate" else (),
                         q.polarities if status=="candidate" else ())
