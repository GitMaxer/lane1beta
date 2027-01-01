"""Incremental source-complete issuance using a trusted guarded owner CAS.

Requires exclusive in-process mutation discipline since current Graph Atlas
has mutable Python internals, no externally authenticated delta. Full issue
is the bootstrap/escape hatch. Stock/Hybrid/Budget pages share issuance rules;
only the stock search adapter is exposed.
"""
from .guard import PersistentGuard as OwnerGuard
from ..purple_hkb_delta_issuance_jan01.issuance import (
    policy,page_seal,eid,Write,Revoke,Plan,Pending,Issued,
)
from ..purple_hkb_compact_issuance_jan01.directory import apply,lookup,descriptor,seal
from ..purple_hkb_key_audit_jan01.incidence import Incidence
from .delta_audit import DeltaAudit as AtlasAudit
from .atlas import PersistentAtlas,bootstrap
from ..hkb.contract import Observation,require
from ..hkb.body import KnowledgeBody,_receipt
from ..hkb.joint import factual
from ..hkb.superposition import Memory,Page,Slot,_probe
from ..hkb.hybrid_pages import HybridPage
from ..purple_hkb_complete_issuance_jan01.complete import CompleteSeal,_same_field,TYPES,_blocks

class Gate:
    guard_type=OwnerGuard
    def __init__(self,memory,owner,*,prior=None):
        require(type(owner)is KnowledgeBody and type(memory) in TYPES and memory.owner is owner and type(owner._atlas)is PersistentAtlas,"typed same immutable owner")
        require(bootstrap(owner).seal==owner._atlas._state.seal,"incomplete immutable Atlas bootstrap root")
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
        self.guard=self.guard_type(owner)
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
        shadow=self.incidence.stage(self.guard);snapshot=self.guard.begin()
        direct=set();source_ids=set();event_ids=set();charts=set();writes=0;undo=None
        try:
            atlas_audit=AtlasAudit(self.owner)
            for op in plan.operations:
                if type(op)is Write:
                    row=Observation.parse(op.packet,self.owner.parameters)
                    sid=row.source
                    old=self.owner._active.get(sid);oldrow=old[1] if old else None
                    shadow.capture(row,oldrow);old_entry=atlas_audit.before(sid)
                    before=self.owner._atlas.epoch
                    change=self.owner.write(op.packet,expected_prior=op.expected_prior)
                    now=self.owner._active.get(sid)
                    require(now is not None and now[1]==row and change.source==sid and change.revision==row.revision and change.receipt==_receipt(now[0]),
                            "source write receipt mismatch")
                    require(self.owner._atlas.current(self.owner._owner,now[0]),"unregistered source")
                    if self.owner._atlas.epoch==before:
                        require(change.operation=="replay" or oldrow==row,"unregistered mutation")
                        shadow.end(False);atlas_audit.replay()
                        continue
                    require(change.operation=="write" and self.owner._atlas.epoch==before+1,"unexpected owner epoch")
                    affected_rows=(row,) if oldrow is None else (oldrow,row)
                    if oldrow is not None:shadow.touch(oldrow,-1)
                    shadow.touch(row,1)
                    require(self.owner._journal[-1]==("write",self.owner._atlas._sources[sid].record.raw),"source journal receipt mismatch")
                    atlas_audit.write(sid,old_entry,row)
                else:
                    sid=op.receipt[0]
                    _,row=self.owner._active[sid]
                    shadow.capture(row);old_entry=atlas_audit.before(sid)
                    before=self.owner._atlas.epoch
                    change=self.owner.revoke(op.receipt)
                    require(sid not in self.owner._active and self.owner._atlas.epoch==before+1 and
                            change.operation=="revoke" and change.receipt==op.receipt,"source revoke mismatch")
                    affected_rows=(row,)
                    shadow.touch(row,-1)
                    require(self.owner._journal[-1]==("revoke",op.receipt),"source journal receipt mismatch")
                    atlas_audit.revoke(sid,old_entry)
                shadow.end(True)
                writes+=1;source_ids.add(sid)
                for r in affected_rows:
                    direct.update(self.owner._keys(r));event_ids.add(eid(r));charts.add(r.chart_key)
            touched=self.guard.tracker.touched
            require(touched["active"]==source_ids and touched["postings"]<=direct and touched["counts"]<=event_ids
                    and touched["members"]<=charts,"unregistered owner mutation")
            require(self.owner._atlas.epoch==self.guard.epoch+writes and len(self.owner._journal)==self.guard.journal_len+writes,
                    "partial/reordered source transaction")
            shadow.validate();audit_metrics=atlas_audit.validate()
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
                                      event_memberships_checked=len(shadow.sources),
                                      max_precise_preimages=shadow.max_precise_preimages,precise_mutations=self.guard.tracker.total_mutations,**audit_metrics))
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
