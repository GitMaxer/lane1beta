"""RFC19 current-source UKC bridge, candidate-only.

Uses the actual pinned KnowledgeCore and WitnessFabric, not the native
owner, fact registry or row lease. A trusted caller supplies measurements
from its observation hook. Does NOT prove that the caller ran physics.
No query(target_role), fact answer lookup, teacher IDs, trace admission or
native writer. The scope is disposable, not a persistent authority.
"""
from dataclasses import dataclass
import asyncio
import hashlib
import inspect
import os
from pathlib import Path
import threading

from knowledge_core import KnowledgeCore, Cue
from witness_fabric import Witness, WitnessFabric
from compositional_routing import CompositionalRouter
from semantic_atlas import _id
from semantic_genome import digest

CORE_SHA="c96a45a15f265ae4cc5ee1e676390fcc96760e818d629e1983e7529c0802b8d2"
WITNESS_SHA="f8b603468ce59ec184923302e2e46db298712ef8ea8379163d5b340fd1a3ced9"
MAX_WITNESSES=8
MAX_CURRENT_WITNESSES=64


def _owner():
    try: task=asyncio.current_task()
    except RuntimeError: task=None
    return os.getpid(),threading.get_ident(),task


def _sha(cls):
    return hashlib.sha256(Path(inspect.getsourcefile(cls)).read_bytes()).hexdigest()


@dataclass(frozen=True,eq=False)
class SourceBinding:
    cue: Cue
    occurrence: str
    witnesses: tuple  # actual currently issued WitnessFabric objects


@dataclass(frozen=True,eq=False)
class ProposalReceipt:
    scope: str
    epoch: int
    source_digest: str
    frame: str
    bank: str
    world: str
    tick: int
    observation_digest: str
    prediction: object
    authority: bool=False
    execution_permitted: bool=False
    trace_authority: bool=False


class SourceBoundRouting:
    def __init__(self,core,scope,input_roles,bank_blob,*,bank_digest,frame_id,source_digest=None,policy="fast_guard"):
        if (type(core) is not KnowledgeCore or type(core.witnesses) is not WitnessFabric
                or _sha(KnowledgeCore)!=CORE_SHA or _sha(WitnessFabric)!=WITNESS_SHA
                or not _id(scope) or type(input_roles) is not tuple
                or not 1<=len(input_roles)<len(core.roles)
                or len(set(input_roles))!=len(input_roles) or not set(input_roles)<=set(core.roles)):
            raise ValueError("reviewed UKC source-only scope required")
        self._core=core
        self.scope=scope
        self.input_roles=input_roles
        self.epoch=core.epochs.get(scope,0)
        self._owner=_owner()
        self._router=CompositionalRouter(bank_blob,bank_digest=bank_digest,frame_id=frame_id,
                                          source_digest=source_digest,policy=policy)
        self._pending=None
        self._historical=[]
        self._last_tick=-1
        self._quarantined=False

    def _binding_pin(self,bindings):
        if type(bindings) is not tuple or len(bindings)!=len(self.input_roles):
            raise ValueError("declared input roles required")
        query_ids=set()
        pins=[]
        for role,b in zip(self.input_roles,bindings):
            if (type(b) is not SourceBinding or type(b.cue) is not Cue or b.cue.role!=role
                    or not isinstance(b.cue.witnesses,tuple) or len(b.cue.witnesses)>MAX_WITNESSES
                    or not self._core._cue_valid(self.scope,b.cue) or not _id(b.occurrence)
                    or type(b.witnesses) is not tuple or not 2<=len(b.witnesses)<=MAX_WITNESSES):
                raise ValueError("invalid input cue/source binding")
            query_ids.add(b.cue.query_id)
            anchor=self._core.anchors.index(b.cue.identity)
            refs=[]
            for w in b.witnesses:
                if (type(w) is not Witness or w.scope!=self.scope or w.subject!=b.occurrence
                        or self._core.witnesses.latest.get((w.scope,w.subject,w.witness)) is not w
                        or not w.active):
                    raise ValueError("stale/foreign source witness")
                # Only the caller-declared INPUT role and polarity are
                # inspected. Do not query or expose other participants.
                observed=next((v for k,v in w.claims if k==role),None)
                positive=next((v for k,v in w.claims if k=="__polarity__"),None)
                if observed!=anchor or positive!=1:
                    raise ValueError("unqualified input evidence")
                refs.append((w.witness,w.group,w.rev,w.event))
            if len({r[0] for r in refs})!=len(refs) or len({r[1] for r in refs})<2 or len({r[3] for r in refs})<2:
                raise ValueError("distinct declared source groups required")
            # Source scopes are explicit per INPUT role. Do not select an
            # agreeing witness subset while contradicting positive claims
            # for this same observed input-role occurrence remain current.
            # Negative whole-relation or other-participant claims do not
            # establish a contradictory INPUT identity.
            fabric=self._core.witnesses
            current=fabric.by_subject.get((self.scope,b.occurrence),())
            if len(current)>MAX_CURRENT_WITNESSES or not all(w.witness in current for w in b.witnesses):
                raise ValueError("bounded current input witness inventory required")
            for wid in current:
                w=fabric.latest.get((self.scope,b.occurrence,wid))
                if type(w) is not Witness or (w.scope,w.subject,w.witness)!=(self.scope,b.occurrence,wid):
                    raise ValueError("invalid current input witness inventory")
                if w.active:
                    observed=next((v for k,v in w.claims if k==role),None)
                    positive=next((v for k,v in w.claims if k=="__polarity__"),None)
                    if positive==1 and observed!=anchor:
                        raise ValueError("conflicting current input-role observation")
            pins.append((role,b.cue.identity,b.cue.query_id,b.occurrence,
                         tuple(b.cue.witnesses),tuple(sorted(refs)),self._core.anchors.digest(b.cue.identity)))
        if len(query_ids)!=1:
            raise ValueError("mixed query scopes")
        return digest([self.scope,self.epoch,pins])

    def _invalidate(self):
        self._quarantined=True
        self._pending=None
        # Quarantine the entire disposable learned-credit scope. The
        # detached bank is unchanged. No live authority may be restored.
        self._router.pending=None

    def _check(self):
        if _owner()!=self._owner:
            raise ValueError("foreign owner context")
        if self._quarantined:
            raise ValueError("quarantined source scope")
        if self._core.epochs.get(self.scope,0)!=self.epoch:
            self._invalidate()
            raise ValueError("source epoch changed")
        # Revalidate historical pins as well as current receipts, including
        # direct witness replacement outside the normal epoch API.
        try:
            for bindings,h in self._historical:
                if self._binding_pin(bindings)!=h:
                    raise ValueError("source pin changed")
            if self._pending is not None:
                receipt,bindings,t=self._pending
                if self._binding_pin(bindings)!=receipt.source_digest:
                    raise ValueError("pending source pin changed")
        except (ValueError, KeyError, TypeError):
            self._invalidate()
            raise ValueError("source dependency revoked")

    def issue(self,observation,actions,hints,*,bindings,tick):
        self._check()
        if self._pending is not None or type(tick) is not int or tick<=self._last_tick:
            raise ValueError("live window or nonmonotone tick")
        source=self._binding_pin(bindings)
        t=self._router.issue(observation,actions,hints)
        receipt=ProposalReceipt(self.scope,self.epoch,source,self._router.frame.id,
                                self._router.bank_digest,observation.world,tick,
                                digest(observation.payload()),t.prediction)
        self._pending=(receipt,bindings,t)
        return receipt

    def resolve(self,receipt):
        self._check()
        if self._pending is None or self._pending[0] is not receipt:
            raise ValueError("foreign or expired proposal receipt")
        return receipt.prediction

    def observe(self,receipt,terminal,*,tick):
        self._check()
        if (self._pending is None or self._pending[0] is not receipt
                or type(tick) is not int or tick<=receipt.tick):
            raise ValueError("unmatched actual endpoint")
        _,bindings,t=self._pending
        # Router verifies exact frame, world and row/event sequence. Source
        # epoch/occurrence remain current. Caller attests actual observed
        # endpoint; digest pins its data but not physical authenticity.
        result=self._router.observe(t,terminal)
        self._historical.append((bindings,receipt.source_digest))
        self._last_tick=tick
        self._pending=None
        return dict(scope=self.scope,epoch=self.epoch,source_digest=receipt.source_digest,
                    start_tick=receipt.tick,terminal_tick=tick,terminal_digest=digest(terminal.payload()),
                    candidate_only=True,authority=False,execution_permitted=False,
                    trace_authority=False,route=result)

    def close(self):
        if _owner()!=self._owner:
            raise ValueError("foreign owner context")
        self._invalidate()
