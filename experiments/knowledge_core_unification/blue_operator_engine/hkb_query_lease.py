"""Opt-in single-writer HKB numerical query lease; never caches facts.

Fresh KnowledgeBody.interact and existing BoundOperatorReader dependency
admission on every access. Only the exact unweighted page feature@memory is
cached. Physical epoch/tick provenance is an explicit caller contract; the
adapter cannot independently authenticate hardware or advance its clock.
"""
from __future__ import annotations
from dataclasses import dataclass,replace
from contextlib import contextmanager
from hashlib import sha256
from time import perf_counter_ns
import numpy as np
from ..hkb.body import Interaction
from ..hkb.contract import Query
from .engine import KnowledgeFrame,Cost
from .prepared import PreparedRead
from .query_session import PreparedModelHandle,PreparedSession,SessionRead,StaleSession
from .hkb_bridge import BoundOperatorReader,_location
from .work_budget import WorkBudget,BudgetExceeded


@dataclass(frozen=True)
class LeaseInteraction:
    hkb:Interaction|None
    frame_identity:str
    gate_digest:str
    operator_status:str
    resolution:PreparedRead|SessionRead|None
    path:str
    reason:str|None
    generation:int
    model_digest:str
    atlas_epoch:int|None
    _binding:object
    numeric_ns:int=0
    work_quote:Cost|None=None
    @property
    def execution_permitted(self):return False


@dataclass
class _Lease:
    token:object
    physical_owner:object
    physical_epoch:object
    query:bytes
    frame_identity:str
    atlas:object
    body_owner:object
    epoch:int
    stride:int
    next_tick:int
    session:PreparedSession


class HKBQueryLease:
    """One active lease. Disabled by default; existing body/bridge untouched.

    Call begin at a trusted query onset. Use the returned opaque token for
    successive reads at a known fixed cadence (1 by default). A caller that
    sees rollback, unknown physical history, model/source mutation or query
    end calls invalidate immediately. A changed h, source, tick, epoch,
    token or owner also closes the lease automatically. When factual and
    model dependencies remain current the *current* read falls back to the
    strongest exact uncached numerical path (never silently re-arms).

    Model revision is different: pinned FIT/CAL source binding no longer
    authorizes a changed prepared bank, so refuse and explicitly construct
    a new BoundOperatorReader + model handle + lease adapter. A concurrent
    Atlas/model mutation invalidates the entire in-flight hypothesis; the
    fresh evidence is also discarded if the Atlas mutated mid-read.
    """
    def __init__(self,bridge,model,*,enabled=False,payload_cap=96):
        if (not isinstance(bridge,BoundOperatorReader)or not isinstance(model,PreparedModelHandle)
            or type(enabled)!=bool or type(payload_cap)!=int or payload_cap<0):raise ValueError('explicit existing bridge/model and bounded cache policy required')
        gen=model.generation
        if gen._source is not bridge._reader or not gen.structure_current():raise ValueError('model does not match existing evidence-bound reader')
        self._bridge=bridge;self._model=model;self._gen=gen;self._body=bridge._body
        self._enabled=enabled;self._cap=payload_cap;self._binding=object();self._lease=None
        self._authority_binding=bridge._binding;self._deps=bridge._deps;self._location=bridge._location
        self._authority_owner=bridge._owner;self._authority_atlas=bridge._atlas
        self._invalidations=0;self._last_reason=None
    @property
    def active(self):return self._lease is not None
    @property
    def payload_bytes(self):return 0 if self._lease is None else self._lease.session.cached_payload_bytes
    @property
    def invalidations(self):return self._invalidations
    @property
    def last_reason(self):return self._last_reason
    def invalidate(self,reason='caller invalidated physical generation'):
        if not isinstance(reason,str)or not reason:raise ValueError('explicit lifecycle reason required')
        if self._lease is not None:
            self._lease.session.close(reason);self._lease=None;self._invalidations+=1
        self._last_reason=reason
    def close(self):self.invalidate('query ended')
    def _binding_current(self):
        b=self._bridge
        return (b._binding is self._authority_binding and b._deps is self._deps and b._location is self._location
                and b._owner is self._authority_owner and b._atlas is self._authority_atlas and b._body is self._body)
    def _model_current(self):
        return (self._model.generation is self._gen and self._bridge._reader is self._gen._source
                and self._bridge._body is self._body and self._gen.structure_current())
    def _atlas_pin(self):return self._body._owner,self._body._atlas,self._body._atlas.epoch
    def _same_pin(self,pin):
        now=self._atlas_pin();return now[0] is pin[0] and now[1] is pin[1] and now[2]==pin[2]
    def begin(self,packet,frame,physical_owner,physical_epoch,tick,*,stride=1):
        if not self._enabled:raise ValueError('opt-in numerical session disabled')
        if self.active:raise StaleSession('previous query lease must close')
        if not self._model_current() or not self._binding_current():raise StaleSession('model/evidence revision requires explicit fresh binding')
        if (physical_owner is None or physical_epoch is None or type(tick)!=int or tick<0
            or type(stride)!=int or stride<1 or not isinstance(frame,KnowledgeFrame)):
            raise ValueError('known owner/physical epoch/query/frame/tick cadence required')
        q=Query.parse(packet).wire();owner,atlas,epoch=self._atlas_pin()
        if owner is not self._bridge._owner or atlas is not self._bridge._atlas or type(epoch)!=int or epoch<0:
            raise StaleSession('HKB authority changed')
        token=object();session=PreparedSession(self._model,physical_owner,physical_epoch,q,frame,tick,
            max_payload_bytes=self._cap,cache_nodes=False,require_consecutive=stride==1)
        self._lease=_Lease(token,physical_owner,physical_epoch,q,frame.identity,atlas,owner,epoch,stride,tick,session)
        return token
    @contextmanager
    def query(self,packet,frame,physical_owner,physical_epoch,tick,*,stride=1):
        token=self.begin(packet,frame,physical_owner,physical_epoch,tick,stride=stride)
        try:yield token
        finally:self.close()
    def _lease_reason(self,q,frame,token,owner,physical_epoch,tick,pin):
        s=self._lease
        if s is None:return 'no qualified lease'
        if token is not s.token:return 'unknown query lease token'
        if owner is not s.physical_owner or physical_epoch is not s.physical_epoch:return 'physical owner/epoch changed'
        if q!=s.query or frame.identity!=s.frame_identity:return 'query/source frame changed'
        if type(tick)!=int or tick!=s.next_tick:return 'unexpected physical tick/gap'
        if pin[0] is not s.body_owner or pin[1] is not s.atlas or pin[2]!=s.epoch:return 'HKB revision/owner epoch changed'
        return None
    def read(self,packet,frame,g,*,lease=None,physical_owner=None,physical_epoch=None,tick=None,budget=None):
        try:
            if budget is not None and not isinstance(budget,WorkBudget):raise ValueError('explicit WorkBudget required')
            q=Query.parse(packet).wire()
            source_gate=np.asarray(g,dtype='<f8');gate=np.frombuffer(np.ascontiguousarray(source_gate).tobytes(),dtype='<f8')
            if (not isinstance(frame,KnowledgeFrame)or source_gate.shape!=(len(self._gen.pages),)
                or not np.isfinite(gate).all()or np.any(gate<0)or not np.isclose(gate.sum(),1,atol=1e-12)):
                raise ValueError('valid independent frame/gate required')
            if (frame.names,frame.widths)!=(self._gen.names,self._gen.widths):raise ValueError('source signature mismatch')
        except Exception:
            self.invalidate('invalid source/query/gate');raise
        pin=self._atlas_pin()
        try:interaction=self._body.interact(q)
        except Exception:
            self.invalidate('factual read failed');raise
        gd=sha256(gate.tobytes()).hexdigest();numeric_ns=0;quote=None
        def result(status,res=None,path='refused',reason=None,hkb=interaction):
            return LeaseInteraction(hkb,frame.identity,gd,status,res,path,reason,self._gen.serial,self._gen.content_digest,pin[2],self._binding,numeric_ns,quote)
        if not self._same_pin(pin):
            self.invalidate('HKB changed during factual read');return result('changed_during_read',reason=self._last_reason,hkb=None)
        # Factual authority always wins. No numerical fallback for disputed or
        # revoked calibration, wrong location or a changed model binding.
        try:
            status=interaction.evidence.status
            if status not in ('observed','unknown'):
                self.invalidate('factual authority refused');return result('evidence_refused:'+status,reason=self._last_reason)
            if _location(q)!=self._bridge._location:
                self.invalidate('query location refused');return result('location_refused',reason=self._last_reason)
            if not self._model_current():
                self.invalidate('model generation/structure changed');return result('model_generation_refused',reason=self._last_reason)
            if not self._binding_current():
                self.invalidate('evidence binding changed');return result('evidence_binding_refused',reason=self._last_reason)
            permitted=self._bridge.dependencies_current()
            if not self._same_pin(pin):
                self.invalidate('HKB changed during dependency check');return result('changed_during_read',reason=self._last_reason,hkb=None)
            if not permitted:
                self.invalidate('stale FIT/CAL dependencies');return result('stale_dependencies',reason=self._last_reason)
        except Exception:
            self.invalidate('invalid evidence/dependency read');raise
        reason=self._lease_reason(q,frame,lease,physical_owner,physical_epoch,tick,pin)if self._enabled else 'session disabled'
        if budget is not None:
            try:
                quote=self._gen._source.quote(frame,gate,trace=False)
                # Conservative full uncached work, plus upper bound on page-only
                # cache-hit trace counters; never assume a cache hit to admit.
                if reason is None:quote=replace(quote,cached_steps=int(np.count_nonzero(gate)))
                budget.require(quote)
            except BudgetExceeded as e:
                self.invalidate('conservative budget refused');return result('budget_refused',reason=str(e))
            except Exception:
                self.invalidate('work quote failed');raise
        if reason is None:
            s=self._lease
            t=perf_counter_ns()
            try:
                res=s.session.read(physical_owner,physical_epoch,q,frame,gate,tick,self._gen,trace=False)
                s.next_tick=tick+s.stride;path='session'
            except StaleSession as e:
                reason=str(e);self.invalidate(reason)
            except Exception:
                self.invalidate('numerical read error');raise
            finally:numeric_ns+=perf_counter_ns()-t
        if reason is not None:
            had=self.active or lease is not None
            self.invalidate(reason)
            # A changed structure never authorizes numerical execution.
            if not self._model_current():return result('model_generation_refused',reason='model generation/structure changed')
            t=perf_counter_ns()
            try:res=self._gen._source.read(frame,gate,trace=False)
            except Exception:
                self.invalidate('uncached numerical error');raise
            finally:numeric_ns+=perf_counter_ns()-t
            path='fallback'if had and self._enabled else 'uncached'
        if not self._same_pin(pin):
            self.invalidate('HKB changed during numerical read');return result('changed_during_read',reason=self._last_reason,hkb=None)
        if not self._model_current():
            self.invalidate('model changed during numerical read');return result('model_generation_refused',reason=self._last_reason)
        if not self._binding_current():
            self.invalidate('evidence binding changed during read');return result('evidence_binding_refused',reason=self._last_reason)
        if budget is not None:
            try:
                if any(getattr(res.costs,k)>getattr(quote,k)for k in res.costs.__dataclass_fields__):
                    raise RuntimeError('numerical ledger exceeded conservative quote')
                budget.require(res.costs)
            except Exception:
                self.invalidate('actual work ledger failed quote');raise
        return result('hypothesis',res,path,reason if path!='session' else None)

    def audit_current(self,value,frame,g):
        """Fresh uncached exact audit, not a reuse credential or authorization.

        Deliberately rejects old Atlas epochs even if a particular fact still
        agrees after unrelated updates. It never uses the active page cache.
        """
        if (not isinstance(value,LeaseInteraction)or value._binding is not self._binding
            or value.operator_status!='hypothesis'or value.hkb is None or value.resolution is None
            or value.atlas_epoch!=self._atlas_pin()[2]or not self._model_current()or not self._binding_current()):return False
        try:
            uncached=HKBQueryLease(self._bridge,self._model)
            fresh=uncached.read(value.hkb.query,frame,g)
            a,b=value.hkb,fresh.hkb
            return bool(fresh.operator_status=='hypothesis' and b is not None
                and fresh.atlas_epoch==value.atlas_epoch and fresh.generation==value.generation
                and fresh.model_digest==value.model_digest and fresh.frame_identity==value.frame_identity
                and fresh.gate_digest==value.gate_digest and a.query==b.query and a.evidence==b.evidence
                and a.candidates==b.candidates and replace(a.prediction,route='deep')==replace(b.prediction,route='deep')
                and fresh.resolution.selected==value.resolution.selected
                and fresh.resolution.frame_identity==value.resolution.frame_identity
                and fresh.resolution.values.dtype==value.resolution.values.dtype
                and fresh.resolution.values.shape==value.resolution.values.shape
                and fresh.resolution.values.tobytes()==value.resolution.values.tobytes())
        except (ValueError,TypeError,FloatingPointError,AttributeError):return False
