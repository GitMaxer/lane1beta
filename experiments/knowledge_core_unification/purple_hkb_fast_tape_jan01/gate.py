"""Actual receipt-authorized calibration source + fast tape transaction.

Uses Wave8 immutable Atlas receipt/path proof and Wave7 precise guarded
KnowledgeBody keys. No HKB memory issue/geometry duplication for training
sample updates. Only authenticated changed event IDs reach the local tape.
"""
from dataclasses import dataclass
from time import perf_counter
from ..hkb.contract import Observation,require
from ..hkb.body import KnowledgeBody,_receipt,_id
from ..purple_hkb_delta_issuance_jan01.issuance import Write,Revoke
from ..purple_hkb_key_audit_jan01.incidence import Incidence
from ..purple_hkb_persistent_atlas_jan01.atlas import PersistentAtlas
from ..purple_hkb_persistent_atlas_jan01.guard import PersistentGuard
from ..purple_hkb_persistent_atlas_jan01.delta_audit import DeltaAudit
from .tape import Tape,Stage

def eid(r):return _id(r.scope,r.event)
@dataclass(frozen=True,slots=True)
class Plan:
    token:object
    ops:tuple

class TapeGate:
    def __init__(self,owner):
        require(type(owner)is KnowledgeBody and type(owner._atlas)is PersistentAtlas,"actual immutable calibration source")
        self.owner=owner;self.tape=Tape(owner);self.incidence=Incidence(owner);self.guard=PersistentGuard(owner)
        self.tape.guard=self.guard;self.plan=None
        require(self.tape.current(),"stale initial tape")
    def prepare(self,operations):
        require(self.tape.current() and self.plan is None,"stale/reordered calibration tape")
        ops=tuple(operations)
        require(0<len(ops)<=64 and all(type(o)in (Write,Revoke)for o in ops),"bounded source batch")
        require(all(type(o.packet)is bytes if type(o)is Write else type(o.receipt)is tuple for o in ops),"immutable source input")
        self.plan=Plan(self.tape.token,ops);return self.plan
    def cancel(self,plan):
        require(plan is self.plan,"unknown source plan");self.plan=None
    def commit(self,plan):
        require(plan is self.plan and plan.token is self.tape.token and self.tape.current(),"stale/foreign source plan")
        self.plan=None;start=perf_counter();oldstate=self.tape.state;olddelta=self.tape.delta;oldtoken=self.tape.token
        shadow=self.incidence.stage(self.guard);snapshot=self.guard.begin()
        direct=set();source_ids=set();event_ids=set();charts=set();writes=0;source_undo=None;tape_undo=None;stage=None
        try:
            audit=DeltaAudit(self.owner)
            for op in plan.ops:
                if type(op)is Write:
                    row=Observation.parse(op.packet,self.owner.parameters);sid=row.source
                    old=self.owner._active.get(sid);oldrow=old[1]if old else None
                    shadow.capture(row,oldrow);old_entry=audit.before(sid)
                    epoch=self.owner._atlas.epoch
                    change=self.owner.write(op.packet,expected_prior=op.expected_prior);now=self.owner._active.get(sid)
                    require(now is not None and now[1]==row and change.source==sid and change.revision==row.revision
                            and change.receipt==_receipt(now[0]) and self.owner._atlas.current(self.owner._owner,now[0]),"source write receipt mismatch")
                    if self.owner._atlas.epoch==epoch:
                        require(change.operation=="replay" or oldrow==row,"unregistered replay")
                        shadow.end(False);audit.replay();continue
                    require(change.operation=="write" and self.owner._atlas.epoch==epoch+1,"unexpected source epoch")
                    affected=(row,)if oldrow is None else(oldrow,row)
                    if oldrow is not None:shadow.touch(oldrow,-1)
                    shadow.touch(row,1)
                    require(self.owner._journal[-1]==("write",self.owner._atlas._sources[sid].record.raw),"source journal receipt mismatch")
                    audit.write(sid,old_entry,row)
                else:
                    sid=op.receipt[0];_,row=self.owner._active[sid]
                    shadow.capture(row);old_entry=audit.before(sid);epoch=self.owner._atlas.epoch
                    change=self.owner.revoke(op.receipt)
                    require(sid not in self.owner._active and self.owner._atlas.epoch==epoch+1
                            and change.operation=="revoke" and change.receipt==op.receipt,"source revoke mismatch")
                    affected=(row,);shadow.touch(row,-1)
                    require(self.owner._journal[-1]==("revoke",op.receipt),"source journal receipt mismatch")
                    audit.revoke(sid,old_entry)
                shadow.end(True);writes+=1;source_ids.add(sid)
                for r in affected:
                    direct.update(self.owner._keys(r));event_ids.add(eid(r));charts.add(r.chart_key)
            touched=self.guard.tracker.touched
            require(touched["active"]==source_ids and touched["postings"]<=direct and touched["counts"]<=event_ids
                    and touched["members"]<=charts,"unregistered owner mutation")
            require(self.owner._atlas.epoch==self.guard.epoch+writes and len(self.owner._journal)==self.guard.journal_len+writes,
                    "partial/reordered source transaction")
            shadow.validate();metrics=audit.validate();source_ms=(perf_counter()-start)*1000
            t=perf_counter()
            # Actual HKB factual qualification also depends on competing
            # event IDs at either ordered route, not only the edited event.
            # The precise owner shadow derives every old/new affected prefix
            # across all current variants of the changed event.
            requalified=set(event_ids)
            for prefix in shadow.affected:requalified.update(self.owner._postings.get(prefix,{}))
            stage=Stage(self.tape,requalified);tape_ms=(perf_counter()-t)*1000
            source_undo=shadow.publish();t=perf_counter();tape_undo=stage.publish();tape_ms+=(perf_counter()-t)*1000
            self.tape.state=self.owner._atlas._state;self.tape.delta=self.owner._atlas._last_delta;self.tape.token=object()
            self.guard.finish()
            return dict(writes=writes,source_ms=source_ms,tape_ms=tape_ms,tape_direct_events=len(event_ids),tape_requalified_events=len(requalified),**metrics,**stage.metrics)
        except Exception:
            if tape_undo is not None:stage.rollback(tape_undo)
            if source_undo is not None:shadow.rollback_publish(source_undo)
            self.tape.state=oldstate;self.tape.delta=olddelta;self.tape.token=oldtoken
            self.guard.rollback(snapshot)
            raise
    def transact(self,ops):return self.commit(self.prepare(ops))
