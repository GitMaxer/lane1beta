"""Incremental source-complete issuance using a trusted guarded owner CAS.

Requires exclusive in-process mutation discipline since current Graph Atlas
has mutable Python internals, no externally authenticated delta. Full issue
is the bootstrap/escape hatch. Stock/Hybrid/Budget pages share issuance rules;
only the stock search adapter is exposed.
"""
from dataclasses import dataclass
from collections import Counter,defaultdict
from hashlib import sha256
from .guard import OwnerGuard
from .inventory import validate_atlas_inventory,validate_event_witnesses
from .directory import apply,lookup,records,descriptor,seal
from ..hkb.contract import Observation,encode,require
from ..hkb.body import KnowledgeBody,_id,_receipt
from ..hkb.joint import factual
from ..hkb.superposition import Memory,Page,Slot,_probe
from ..hkb.hybrid_pages import HybridPage
from ..purple_hkb_complete_issuance_jan01.complete import CompleteSeal,_same_field,TYPES,_blocks

def policy(m):
    return (type(m),m.predicates,m.seed,getattr(m,"width",None),getattr(m,"load_fraction",None),
            getattr(m,"geometry_mode",None),getattr(m,"budget",None),getattr(m,"optimize",None))

def page_seal(p):
    h=sha256(encode([type(p).__name__,getattr(p,"mode",None),len(p.signal),
                     [(s.key,hex(s.mask),s.proof) for s in p.slots]]))
    h.update(p.signal);return h.hexdigest()

def eid(row):return _id(row.scope,row.event)

class Incidence:
    """Trusted derived postings + reverse event incidence. Counts only."""
    def __init__(self,owner):
        self.owner=owner
        inventory=validate_atlas_inventory(owner)
        self.postings,self.events,self.sources=inventory.postings,inventory.events,inventory.sources
        self.metrics=inventory.metrics
    def validate_event(self,e,ids):return validate_event_witnesses(self.owner,e,ids)
    def stage(self):return IncidenceDelta(self)

class IncidenceDelta:
    def __init__(self,base):
        self.base=base;self.postings={};self.events={};self.sources={};self.affected=set()
    def event(self,e):return self.events.get(e,self.base.events.get(e,{}))
    def posting(self,k):return self.postings.get(k,self.base.postings.get(k,{}))
    def touch(self,row,delta):
        e=eid(row)
        self.affected.update(self.event(e))
        event=self.events.setdefault(e,Counter(self.base.events.get(e,{})))
        ids=self.sources.setdefault(e,set(self.base.sources.get(e,())))
        if delta==1:
            require(row.source not in ids,"duplicate incidence source");ids.add(row.source)
        else:
            require(row.source in ids,"missing incidence source");ids.remove(row.source)
        for k in self.base.owner._keys(row):
            h=self.postings.setdefault(k,Counter(self.base.postings.get(k,{})))
            h[e]+=delta;event[k]+=delta
            require(h[e]>=0 and event[k]>=0,"incidence underflow")
            if h[e]==0:del h[e]
            if event[k]==0:del event[k]
            self.affected.add(k)
        self.affected.update(event)
    def validate(self):
        for k in self.affected:
            require(dict(self.posting(k))==dict(self.base.owner._postings.get(k,{})),"changed source incidence disagreement")
        for e,ids in self.sources.items():
            require(self.base.owner._counts.get(e,0)==len(ids),"changed event count disagreement")
            self.base.validate_event(e,ids)
        require(len(self.base.owner._active)==len(self.base.owner._atlas._sources),"unregistered source count")
    @staticmethod
    def rollback_publish(undo):
        for target,k,present,prior in reversed(undo):
            if present:target[k]=prior
            else:target.pop(k,None)
    def publish(self):
        undo=[]
        try:
            for target,updated in ((self.base.postings,self.postings),(self.base.events,self.events),(self.base.sources,self.sources)):
                for k,v in updated.items():
                    undo.append((target,k,k in target,target.get(k)))
                    if v:target[k]=v
                    else:target.pop(k,None)
        except Exception:
            self.rollback_publish(undo);raise
        return undo

@dataclass(frozen=True)
class Write:
    packet:bytes
    expected_prior:int|None

@dataclass(frozen=True)
class Revoke:
    receipt:tuple

@dataclass(frozen=True)
class Plan:
    serial:int
    prior:object
    operations:tuple

@dataclass(frozen=True)
class Pending:
    serial:int
    prior:object
    epoch:int
    root:object
    count:int
    affected:tuple
    source_seal:str
    metrics:object

@dataclass(frozen=True)
class Issued:
    gate:object
    memory:object
    epoch:int
    root:object
    count:int
    generation:str
    pages:tuple
    metrics:object
    def current(self):
        g=self.gate;m=self.memory
        try:
            return (g.issued is self and g.pending is None and g.guard.current()
                    and g.guard.epoch==self.epoch==m.epoch and m.owner is g.owner
                    and m.generation==self.generation and _blocks(m) is self.pages and policy(m)==g.policy
                    and m.current() and m.content_current())
        except (ValueError,TypeError,AttributeError):return False
    def query(self,routes,**kwargs):
        from ..hkb.sealed_read import SealedMemory
        from ..purple_hkb_sparse_route_certificate_jan01.adapter import Session
        require(self.current() and type(self.memory)is Memory,"stock query adapter requires current complete issuance")
        result=Session(SealedMemory(self.memory),self.gate.owner).query(routes,**kwargs)
        require(self.current(),"changed complete source")
        return result

class Gate:
    def __init__(self,memory,owner,*,prior=None):
        require(type(owner)is KnowledgeBody and type(memory) in TYPES and memory.owner is owner,"typed same owner")
        # A current prior issuance can save duplicate field verification. The
        # exact Atlas/source inventory guard still runs once before accepting
        # the owner into the exclusive local CAS protocol.
        if prior is None:
            full=CompleteSeal.issue(memory,owner)
        else:
            require(type(prior)is CompleteSeal and prior.owner is owner and prior.memory is memory and prior.current(),
                    "stale or foreign full issuance")
            full=prior
        self.owner=owner;self.predicates=memory.predicates;self.policy=policy(memory)
        self.incidence=Incidence(owner)
        self.guard=OwnerGuard(owner)
        require(full.current(),"bootstrap owner changed")
        root,n=apply(None,{s.key:descriptor(s) for p in _blocks(memory) for s in p.slots})
        self._page_pins={id(p):(p,page_seal(p)) for p in _blocks(memory)}
        self._source_root=root;self._serial=0;self.plan=None;self.pending=None
        self.issued=Issued(self,memory,memory.epoch,root,full.count,memory.generation,_blocks(memory),dict(bootstrap_nodes=n,**self.incidence.metrics))
    def prepare(self,prior,operations):
        require(prior is self.issued and prior.current() and self.plan is None and self.pending is None,"stale/reordered issuance")
        ops=tuple(operations)
        require(0<len(ops)<=64 and all(type(o) in (Write,Revoke) for o in ops),"bounded operations")
        require(all(type(o.packet)is bytes if type(o)is Write else type(o.receipt)is tuple for o in ops),"immutable input")
        self._serial+=1;self.plan=Plan(self._serial,prior,ops)
        return self.plan
    def cancel(self,plan):
        require(plan is self.plan and self.pending is None,"unknown/canceled plan")
        self.plan=None
    def commit(self,plan):
        require(plan is self.plan and plan.prior is self.issued and self.issued.current(),"stale/forged/reordered plan")
        self.plan=None
        shadow=self.incidence.stage();snapshot=self.guard.begin()
        direct=set();source_ids=set();event_ids=set();charts=set();writes=0;undo=None
        try:
            for op in plan.operations:
                if type(op)is Write:
                    row=Observation.parse(op.packet,self.owner.parameters)
                    sid=row.source
                    old=self.owner._active.get(sid);oldrow=old[1] if old else None
                    before=self.owner._atlas.epoch
                    change=self.owner.write(op.packet,expected_prior=op.expected_prior)
                    now=self.owner._active.get(sid)
                    require(now is not None and now[1]==row and change.source==sid and change.revision==row.revision and change.receipt==_receipt(now[0]),
                            "source write receipt mismatch")
                    require(self.owner._atlas.current(self.owner._owner,now[0]),"unregistered source")
                    if self.owner._atlas.epoch==before:
                        require(change.operation=="replay" or oldrow==row,"unregistered mutation")
                        continue
                    require(change.operation=="write" and self.owner._atlas.epoch==before+1,"unexpected owner epoch")
                    affected_rows=(row,) if oldrow is None else (oldrow,row)
                    if oldrow is not None:shadow.touch(oldrow,-1)
                    shadow.touch(row,1)
                else:
                    sid=op.receipt[0]
                    _,row=self.owner._active[sid]
                    before=self.owner._atlas.epoch
                    change=self.owner.revoke(op.receipt)
                    require(sid not in self.owner._active and self.owner._atlas.epoch==before+1 and
                            change.operation=="revoke" and change.receipt==op.receipt,"source revoke mismatch")
                    affected_rows=(row,)
                    shadow.touch(row,-1)
                writes+=1;source_ids.add(sid)
                for r in affected_rows:
                    direct.update(self.owner._keys(r));event_ids.add(eid(r));charts.add(r.chart_key)
            touched=self.guard.tracker.touched
            require(touched["active"]==source_ids and touched["postings"]<=direct and touched["counts"]<=event_ids
                    and touched["members"]<=charts,"unregistered owner mutation")
            require(self.owner._atlas.epoch==self.guard.epoch+writes and len(self.owner._journal)==self.guard.journal_len+writes,
                    "partial/reordered source transaction")
            shadow.validate()
            # Source witness delta from actual affected event closure, not caller diff.
            changes={};fact_calls=0
            for prefix in sorted(shadow.affected):
                pred,role=prefix[3:5]
                if pred not in self.predicates:continue
                left,right=self.owner.roles[pred]
                key=prefix+(right if role==left else left,)
                val=None
                if shadow.posting(prefix):
                    fact=factual(self.owner,_probe(key));fact_calls+=1
                    if fact.paired.rows:
                        require(fact.evidence.status=="observed","unqualified source field")
                        val=descriptor(Slot.from_facts(key,fact))
                changes[key]=val
            count=self.issued.count
            for k,v in changes.items():count+=(v is not None)-(lookup(self._source_root,k) is not None)
            root,nodes=apply(self._source_root,changes)
            # Construct the pending record before publication. All validation
            # succeeds before the local index and source frontier advance.
            p=Pending(plan.serial,plan.prior,self.owner._atlas.epoch,root,count,tuple(sorted(changes)),
                      seal(root),dict(writes=writes,source_fact_reads=fact_calls,changed_addresses=len(changes),
                                      witness_nodes=nodes,source_receipts_touched=len(source_ids),
                                      event_memberships_checked=len(shadow.sources)))
            undo=shadow.publish();self.guard.finish()
            self.pending=p
            return p
        except Exception:
            if undo is not None:shadow.rollback_publish(undo)
            self.guard.rollback(snapshot)
            raise
    def issue(self,candidate,delta):
        require(delta is self.pending and delta.prior is self.issued and self.guard.current()
                and delta.epoch==self.guard.epoch,"forged/stale/reordered delta")
        require(type(candidate) in TYPES and candidate.owner is self.owner and candidate.epoch==delta.epoch
                and policy(candidate)==self.policy and candidate.current() and candidate.content_current(),"candidate owner/generation")
        pages=_blocks(candidate)
        expected_type=Page if type(candidate)is Memory else HybridPage
        require(type(pages)is tuple and len({id(p) for p in pages})==len(pages),"duplicate candidate page")
        require(all(type(p)is expected_type and type(p.signal)is bytes and
                    (len(p.signal)==candidate.width*8 if hasattr(candidate,"width") else len(p.signal) in (2048,4096))
                    and type(p.slots)is tuple and bool(p.slots) and all(type(s)is Slot for s in p.slots)
                    for p in pages),"unissued page codec/layout")
        old=self._page_pins;seen={id(p) for p in pages}
        changes={};new_pins={};new_pages=[];verified=0
        for pid,(p,proof) in old.items():
            require(page_seal(p)==proof,"old issued page altered")
            if pid not in seen:
                for s in p.slots:changes[s.key]=None
        # Remove every disappeared slot before checking incoming addresses.
        remaining,n=apply(self._source_root,changes);adds={}
        for p in pages:
            if id(p) in old:
                require(old[id(p)][0] is p,"old issued page changed")
                proof=old[id(p)][1]
            else:
                proof=page_seal(p)
                new_pages.append(p)
                decoded=p.unbind(candidate.seed)
                ids={s.key for s in p.slots}
                require(bool(ids) and len(ids)==len(p.slots) and type(decoded)is dict and decoded.keys()==ids,
                        "unrecoverable changed page")
                for slot in p.slots:
                    require(slot.key not in adds and lookup(remaining,slot.key) is None,"duplicate candidate slot")
                    val=descriptor(slot)
                    require(lookup(delta.root,slot.key)==val,"foreign or stale source slot")
                    source=factual(self.owner,_probe(slot.key));verified+=1
                    require(Slot.from_facts(slot.key,source)==slot and _same_field(decoded[slot.key],source.paired),
                            "suppressed or replaced source field")
                    adds[slot.key]=val
            new_pins[id(p)]=(p,proof)
        candidate_root,nn=apply(remaining,adds)
        require(seal(candidate_root)==delta.source_seal,"incomplete source inventory")
        require(self.guard.current() and candidate.current() and candidate.content_current()
                and self.guard.epoch==delta.epoch,"concurrent source change")
        result=Issued(self,candidate,delta.epoch,delta.root,delta.count,candidate.generation,pages,
                      dict(delta.metrics,changed_pages=len(new_pages),reused_pages=len(pages)-len(new_pages),
                           verification_fact_reads=verified,directory_nodes=n+nn))
        self.issued=result;self._source_root=delta.root;self._page_pins=new_pins;self.pending=None
        return result
