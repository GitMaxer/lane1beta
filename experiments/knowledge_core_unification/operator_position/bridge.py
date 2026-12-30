"""RFC20 source-qualified, detached position candidate. No native authority.

Source bytes and caller measurements are attested, not authenticated physics.
No target role, fact lookup, native row lease, or trace admission.
"""
from dataclasses import dataclass
import asyncio
import hashlib
import inspect
import os
from pathlib import Path
import threading
import numpy as np
from knowledge_core import KnowledgeCore, Cue
from witness_fabric import Witness, WitnessFabric
from position_operators import HopBatch, PositionBank, digest, frozen, matrix, MAX_POS, MAX_BATCH, MAX_BATCHES

CORE_SHA="c96a45a15f265ae4cc5ee1e676390fcc96760e818d629e1983e7529c0802b8d2"
WITNESS_SHA="f8b603468ce59ec184923302e2e46db298712ef8ea8379163d5b340fd1a3ced9"
ROLES=("actor","relation","position","source")
MAX_BYTES=4096
MAX_WITNESSES=8
MAX_CURRENT_WITNESSES=64
MAX_HISTORY=256

def _owner():
    try: task=asyncio.current_task()
    except RuntimeError: task=None
    return os.getpid(),threading.get_ident(),task

def _sha(cls):
    return hashlib.sha256(Path(inspect.getsourcefile(cls)).read_bytes()).hexdigest()

def source_id(document,revision,raw):
    if (not all(type(v) is str and 0<len(v)<=256 for v in (document,revision))
            or type(raw) is not bytes or not 1<=len(raw)<=MAX_BYTES):
        raise ValueError("invalid bounded source")
    raw.decode("utf8",errors="strict")
    return "source:"+digest([document,revision,hashlib.sha256(raw).hexdigest()])

def step_id(marker,actor_span,span,p):
    return "step:"+digest([marker,actor_span,span,p])

@dataclass(frozen=True,eq=False)
class StepProof:
    action: str
    span: tuple
    witnesses: tuple

@dataclass(frozen=True,eq=False)
class PathProof:
    document: str
    revision: str
    raw: bytes
    cue: Cue
    actor_span: tuple
    steps: tuple

@dataclass(frozen=True,eq=False)
class Proposal:
    scope: str
    epoch: int
    source_digest: str
    tick: int
    prediction: np.ndarray
    accepted: bool
    reason: str
    authority: bool=False
    execution_permitted: bool=False
    trace_authority: bool=False

def _span(raw,span,literal,after=0):
    if (type(span) is not tuple or len(span)!=2 or any(type(v) is not int for v in span)
        or not after<=span[0]<span[1]<=len(raw) or type(literal) is not str
        or not literal or raw[span[0]:span[1]]!=literal.encode("utf8")):
        raise ValueError("mismatched or nonordered byte span")
    return span[1]

class PositionSourceScope:
    def __init__(self,core,scope):
        if (type(core) is not KnowledgeCore or type(core.witnesses) is not WitnessFabric
                or _sha(KnowledgeCore)!=CORE_SHA or _sha(WitnessFabric)!=WITNESS_SHA
                or core.roles!=ROLES or type(scope) is not str or not scope):
            raise ValueError("reviewed source-only schema required")
        self._core=core; self.scope=scope; self.epoch=core.epochs.get(scope,0)
        self._owner=_owner(); self._history=[]; self._captures=[]; self._pending=None
        self._bank=None; self._last_tick=-1; self._quarantined=False; self._veto=False

    def _pin(self,proof):
        if (type(proof) is not PathProof or type(proof.steps) is not tuple
                or not 1<=len(proof.steps)<=MAX_POS+1 or type(proof.cue) is not Cue
                or proof.cue.role!="actor" or proof.cue.query_id!=proof.document
                or len(proof.cue.witnesses)>MAX_WITNESSES
                or not self._core._cue_valid(self.scope,proof.cue)):
            raise ValueError("unqualified path cue")
        marker=source_id(proof.document,proof.revision,proof.raw)
        end=_span(proof.raw,proof.actor_span,proof.cue.identity)
        pins=[]
        for p,step in enumerate(proof.steps):
            if type(step) is not StepProof or type(step.witnesses) is not tuple or not 2<=len(step.witnesses)<=MAX_WITNESSES:
                raise ValueError("invalid step proof")
            end=_span(proof.raw,step.span,step.action,end)
            occ=step_id(marker,proof.actor_span,step.span,p)
            claims=tuple((k,self._core.anchors.index(v)) for k,v in zip(ROLES,
                (proof.cue.identity,step.action,f"pos:{p}",marker))) + (("__polarity__",1),)
            # sorted entire tuple, matching WitnessFabric canonicalization
            claims=tuple(sorted(claims))
            refs=[]
            for w in step.witnesses:
                if (type(w) is not Witness or w.scope!=self.scope or w.subject!=occ or not w.active
                    or self._core.witnesses.latest.get((w.scope,w.subject,w.witness)) is not w
                    or w.claims!=claims):
                    raise ValueError("stale, contradictory, or foreign step evidence")
                refs.append((w.witness,w.group,w.rev,w.event))
            if len({r[0] for r in refs})!=len(refs) or len({r[1] for r in refs})<2 or len({r[3] for r in refs})<2:
                raise ValueError("distinct current source groups required")
            # Fail closed before scanning a potentially large mutable source
            # inventory. Selected current witness IDs must also be indexed.
            fabric=self._core.witnesses
            current=fabric.by_subject.get((self.scope,occ),())
            if len(current)>MAX_CURRENT_WITNESSES or not all(w.witness in current for w in step.witnesses):
                raise ValueError("bounded current step witness inventory required")
            for wid in current:
                w=fabric.latest.get((self.scope,occ,wid))
                if type(w) is not Witness or (w.scope,w.subject,w.witness)!=(self.scope,occ,wid):
                    raise ValueError("invalid current step witness inventory")
                if w.active and w.claims!=claims:
                    raise ValueError("conflicting current step")
            pins.append((occ,step.action,step.span,tuple(sorted(refs))))
        return digest([self.scope,self.epoch,marker,proof.cue.identity,proof.cue.query_id,
                       proof.cue.witnesses,proof.actor_span,pins])

    def _check(self):
        if _owner()!=self._owner: raise ValueError("foreign owner context")
        if self._quarantined: raise ValueError("quarantined source scope")
        try:
            if self._core.epochs.get(self.scope,0)!=self.epoch: raise ValueError("changed source epoch")
            for proof,pin in self._history:
                if self._pin(proof)!=pin: raise ValueError("changed historical source")
            if self._pending is not None:
                ticket,proof,_,_=self._pending
                if self._pin(proof)!=ticket.source_digest: raise ValueError("changed pending source")
        except (ValueError,TypeError,KeyError):
            self._quarantined=True; self._pending=None; self._bank=None
            raise ValueError("source dependency revoked")

    def capture(self,proofs,x,y,*,position,world,group,start_tick,terminal_tick):
        self._check()
        if (self._bank is not None or self._pending is not None or len(self._captures)>=MAX_BATCHES
                or type(proofs) is not tuple or not 1<=len(proofs)<=MAX_BATCH
                or len(self._history)+len(proofs)>MAX_HISTORY or type(position) is not int
                or not 0<=position<=MAX_POS or type(start_tick) is not int or type(terminal_tick) is not int
                or not self._last_tick<start_tick<terminal_tick):
            raise ValueError("invalid capture window or capacity")
        pins=[self._pin(proof) for proof in proofs]
        if any(position>=len(proof.steps) for proof in proofs):
            raise ValueError("step not source-qualified")
        actions={proof.steps[position].action for proof in proofs}
        if len(actions)!=1: raise ValueError("mixed action")
        # Same actor cannot leak into a different split even if document changes.
        sources=tuple(proof.cue.identity for proof in proofs)
        batch=HopBatch(world,group,actions.pop(),position,sources,
            tuple(digest([pin,position,start_tick,terminal_tick]) for pin in pins),
            digest(pins),x,y)
        self._captures.append(batch); self._history.extend(zip(proofs,pins)); self._last_tick=terminal_tick
        return batch

    def fit(self,fit,select,cal):
        self._check()
        if self._bank is not None or self._pending is not None: raise ValueError("already frozen")
        splits=tuple(map(tuple,(fit,select,cal))); data=sum(splits,())
        if len(data)!=len(self._captures) or {id(b) for b in data}!={id(b) for b in self._captures}:
            raise ValueError("exact qualified captures required")
        bank=PositionBank(*splits)
        self._bank=bank
        return bank.receipt()

    def issue(self,proof,start,*,tick):
        self._check()
        if (self._bank is None or self._pending is not None or type(tick) is not int
                or tick<=self._last_tick or len(self._history)>=MAX_HISTORY):
            raise ValueError("invalid proposal window")
        pin=self._pin(proof)
        x=matrix(start)
        if len(x)!=1: raise ValueError("one source anchor per proposal")
        y,r=self._bank.predict(x,tuple(s.action for s in proof.steps))
        if self._veto:
            y=frozen(x); r={"accepted":False,"reason":"prior closed-window veto"}
        t=Proposal(self.scope,self.epoch,pin,tick,y,r["accepted"],r["reason"])
        self._pending=(t,proof,frozen(x),r)
        return t

    def resolve(self,ticket):
        self._check()
        if self._pending is None or self._pending[0] is not ticket: raise ValueError("foreign/expired receipt")
        return ticket.prediction

    def observe(self,ticket,terminal,*,tick):
        self._check()
        if (self._pending is None or self._pending[0] is not ticket
                or type(tick) is not int or tick<=ticket.tick):
            raise ValueError("foreign/expired terminal")
        _,proof,x,_=self._pending
        y=matrix(terminal)
        if y.shape!=x.shape or np.linalg.norm(y)>4: raise ValueError("invalid terminal")
        err=float(np.sum((ticket.prediction-y)**2)); null=float(np.sum((x-y)**2))
        # One-way conservative veto: never learns from or changes its own
        # current prediction. Recovery requires a fresh qualified scope.
        if ticket.accepted and (err>1.05*null+1e-12 or err>.01):
            self._veto=True
        self._history.append((proof,ticket.source_digest)); self._pending=None; self._last_tick=tick
        return {"source_digest":ticket.source_digest,"mse":err,"persistence_mse":null,
                "next_window_veto":self._veto,"terminal_digest":digest(y.tolist()),
                "candidate_only":True,"authority":False,"execution_permitted":False,"trace_authority":False}

    def close(self):
        if _owner()!=self._owner: raise ValueError("foreign owner context")
        self._quarantined=True; self._pending=None; self._bank=None
