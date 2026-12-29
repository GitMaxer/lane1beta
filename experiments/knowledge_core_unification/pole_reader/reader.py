"""Detached actual native CA3 cleanup on witnessed eligible rows + explicit row receipt.
No target IDs, no endpoint inference, no default hook, no live write. CPU pilot.
"""
from __future__ import annotations
import asyncio,hashlib,os,threading,weakref
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from pilot_scope import PilotScope,LiteralOccurrence,PoleRow
import pilot_scope as _pilot
from ziwago.cognition.language.parts.readout_math import ReadoutMath
from ziwago.organism.trainer_handoff import data_sha256
import ziwago.cognition.language.parts.readout_math as _math
PIN='a86fb528024119647bea157e0e82fe528cfafe908f83b40f8b4072555c13205f'
assert hashlib.sha256(Path(_math.__file__).read_bytes()).hexdigest()==PIN
PILOT_PIN='cc306a50a778c0a7bb284dec987598d5263ecfba67a21732549c7d18949e62aa'
assert hashlib.sha256(Path(_pilot.__file__).read_bytes()).hexdigest()==PILOT_PIN
FIELDS=('w_ca3_attractors','w_ca3_sdr','w_ca3_salience','sdr_column_usage')
MIN_PRIMARY=.25
TIE_EPS=1e-6
MAX_ISSUED=64

def _task():
    try:return asyncio.current_task()
    except RuntimeError:return None

def _sha(x):return data_sha256(x)
def _bank_digest(owner):return _sha({k:getattr(owner,k)for k in FIELDS}|{'apical_min_resonance':float(owner.apical_min_resonance)})
def _float_tensor(q,shape):
    return isinstance(q,torch.Tensor)and q.dtype==torch.float32 and q.device.type=='cpu'and tuple(q.shape)==shape and bool(torch.isfinite(q).all())

def _validate_bank(owner,rows,cap):
    if type(rows)is not tuple or len(rows)>cap or any(type(r)is not PoleRow for r in rows):raise ValueError('bounded immutable scope sidecar required')
    n=len(rows)
    for k,shape in zip(FIELDS,((n,64),(n,2048),(n,),(2048,))):
        if not _float_tensor(getattr(owner,k),shape):raise ValueError('finite native CPU bank mismatch')
    if not bool((owner.sdr_column_usage>0).all()):raise ValueError('native positive input usage required')
    if n and not bool(torch.allclose(owner.w_ca3_attractors.norm(dim=1),torch.ones(n),rtol=0,atol=1e-5)):raise ValueError('native unit poles required')
    for i,r in enumerate(rows):
        if type(r.receipt)is not LiteralOccurrence or not isinstance(r.query,np.ndarray)or r.query.dtype!=np.float32 or r.query.shape!=(64,)or r.query.flags.writeable or not np.array_equal(owner.w_ca3_attractors[i].detach().numpy(),r.query):raise ValueError('native sidecar row identity mismatch')

class _View:
    """Detached copy of precisely native fields consumed by ReadoutMath."""
    def __init__(self,owner,ids):
        ix=torch.tensor(ids,dtype=torch.long)
        for k in FIELDS[:3]:setattr(self,k,getattr(owner,k).detach().index_select(0,ix).clone())
        self.sdr_column_usage=owner.sdr_column_usage.detach().clone();self.apical_min_resonance=float(owner.apical_min_resonance)
    def telemetry(self,ids):
        idx=int(self.last_top_pole_idx)
        return dict(row=ids[idx]if idx>=0 else None,resonance=float(self.last_top_pole_resonance),salience=float(self.last_top_pole_salience),no_match=bool(self.last_ca3_no_match),consolidated_boost=bool(self.last_consolidated_boost_applied))

@dataclass(frozen=True,eq=False)
class RowReceipt:
    row:int
    key:tuple
    occurrence_id:str
    input_raw_sha256:str
    registry_epoch:int
    bank_sha256:str
    selected_vec_sha256:str
    score:float

@dataclass(frozen=True,eq=False)
class Decision:
    status:str
    vector:torch.Tensor
    candidates:tuple
    telemetry:dict
    receipt:RowReceipt|None=None
    reason:str=''
    authority:bool=False
    execution_permitted:bool=False

class ReadLease:
    """Explicit revocable read lease, owner identity + writer scope + task/thread.
    Caller must ensure actual query observation from current Flat primary clause;
    receipt alone does not authenticate a caller-provided geometry or external source.
    No multi-hop, no cross-scope recent-pole habituation in scoped pilot.
    """
    def __init__(self,owner,scope: PilotScope,rows:tuple):
        scope.check(owner);_validate_bank(owner,rows,scope.capacity)
        self._owner=weakref.ref(owner);self._scope=scope;self._rows=rows;self._active=True;self._pid=os.getpid();self._tid=threading.get_ident();self._task=_task();self._bank=_bank_digest(owner);self._issued=[];self._trace_pin=_sha([owner.w_episode_trace,owner.w_episode_trace_len])if hasattr(owner,'w_episode_trace')and hasattr(owner,'w_episode_trace_len')else None
    def __enter__(self):return self
    def __exit__(self,*_):self.close()
    def close(self):self._active=False;self._issued.clear()
    def _check(self,owner):
        if not self._active or self._owner() is not owner or self._pid!=os.getpid()or self._tid!=threading.get_ident()or self._task is not _task():raise ValueError('expired/foreign read lease')
        self._scope.check(owner);_validate_bank(owner,self._rows,self._scope.capacity)
        if _bank_digest(owner)!=self._bank:raise ValueError('native bank changed since read lease')
    def _none(self,q,reason):return Decision('NO_AUTHORITY',F.normalize(q.detach(),dim=0).clone(),(),dict(row=None,resonance=0.,salience=1.,no_match=True,consolidated_boost=False),reason=reason)
    def cleanup(self,owner,prompt,receipt,q,q_sdr=None,recent_poles=None):
        self._check(owner)
        if not _float_tensor(q,(64,))or float(q.norm())<=0 or (q_sdr is not None and not _float_tensor(q_sdr,(2048,))):raise ValueError('invalid native query')
        if receipt is None:
            # Exact stock reference path without any witness or permission claim.
            ids=tuple(range(len(self._rows)));view=_View(owner,ids)
            p,info=ReadoutMath.clean_up_stimulus_in_ca3_attractor(view,q,q_sdr,recent_poles=recent_poles)
            self._check(owner)
            return Decision('STOCK_NO_WITNESS',p.clone(),tuple((s,v.clone())for s,v in info),view.telemetry(ids),reason='unscoped stock behavior, not authority')
        if type(prompt)is not str or type(receipt)is not LiteralOccurrence or receipt.raw!=prompt.encode('utf-8')or not self._scope.registry.current(receipt):return self._none(q,'missing_conflicting_revoked_or_mismatched_literal')
        # Minimal one-literal pilot: if the *same* witnessed raw occurrence
        # also contains another current literal with the same input role/class,
        # do not let an arbitrary caller pick which identity drives the row.
        # Registry implementation is fixed by the pilot source pin.
        registry=self._scope.registry
        if any(other.key!=receipt.key and other.scope==receipt.scope and other.source_id==receipt.source_id and other.revision==receipt.revision and other.raw_sha==receipt.raw_sha and other.role==receipt.role and other.source_class==receipt.source_class and registry.current(other)for other in registry._occ.values()):return self._none(q,'ambiguous_multiple_current_input_literals')
        if recent_poles:return self._none(q,'cross_scope_recent_habituation_not_qualified')
        epoch=registry.epoch;ids=self._scope.eligible_rows(owner,self._rows,receipt)
        if not ids:return self._none(q,'no_current_witnessed_row')
        view=_View(owner,ids);p,info=ReadoutMath.clean_up_stimulus_in_ca3_attractor(view,q,q_sdr,recent_poles=None)
        self._check(owner)
        if epoch!=self._scope.registry.epoch or not self._scope.registry.current(receipt)or self._scope.eligible_rows(owner,self._rows,receipt)!=ids:return self._none(q,'scope_changed_during_cleanup')
        if not info or not all(np.isfinite(s) for s,v in info)or info[0][0]<MIN_PRIMARY:return self._none(q,'native_primary_support_below_threshold')
        if len(info)>1 and info[0][0]-info[1][0]<=TIE_EPS:return self._none(q,'ambiguous_native_same_key_top_score')
        tele=view.telemetry(ids);i=tele['row'];assert i in ids and torch.equal(p,owner.w_ca3_attractors[i])
        if len(self._issued)>=MAX_ISSUED:return self._none(q,'read_receipt_budget')
        r=RowReceipt(i,receipt.key,receipt.occurrence_id,receipt.raw_sha,epoch,self._bank,_sha(p),float(info[0][0]))
        self._issued.append((r,receipt));return Decision('SCOPED_CANDIDATE',p.clone(),tuple((s,v.clone())for s,v in info),tele,r,'actual native cleanup restricted before ranking',True,False)
    def resolve(self,owner,selected,receipt):
        self._check(owner)
        found=next(((r,occ)for r,occ in self._issued if r is receipt),None)
        if found is None or not _float_tensor(selected,(64,))or _sha(selected)!=receipt.selected_vec_sha256:return None,0.,'no_current_exact_row_receipt'
        r,occ=found
        if r.registry_epoch!=self._scope.registry.epoch or r.bank_sha256!=self._bank or not self._scope.registry.current(occ)or r.row not in self._scope.eligible_rows(owner,self._rows,occ):return None,0.,'revoked_or_changed_scope'
        view=_View(owner,(r.row,));local,res=ReadoutMath.resolve_episode_pole(view,selected)
        self._check(owner)
        if local!=0 or not np.isfinite(res):return None,float(res),'native_resonance_refusal'
        return r.row,float(res),'exact_same_lease_row_candidate'

    def resolve_transformed(self,owner,source_selected,actual_query,receipt):
        """Validate the actual source-selected row, then evaluate *only* its
        native resonance under a caller-observed decoder/syntax transform.
        No global nearest lookup, no endpoint or response ID in admission.
        Caller must bind actual_query to current native syntax invocation.
        """
        i,_,reason=self.resolve(owner,source_selected,receipt)
        if i is None or not _float_tensor(actual_query,(64,))or float(actual_query.norm())<=0:return None,0.,'no_current_exact_source_row'
        local,res=ReadoutMath.resolve_episode_pole(_View(owner,(i,)),actual_query)
        self._check(owner)
        if receipt.registry_epoch!=self._scope.registry.epoch or local!=0 or not np.isfinite(res):return None,float(res),'native_transformed_resonance_refusal'
        return i,float(res),'scoped_source_row_native_transformed_resonance'
    def apical_context(self,owner,source_selected,actual_syntax_query,receipt):
        """Detached cache-free native trace read for explicit scoped row only.
        Stored native trace (if any) is acquired memory, never used to choose
        the row. Missing/ambiguous native trace stays missing/ambiguous.
        No old q-only cache reuse and no stock fallback on an explicit refusal.
        """
        i,res,reason=self.resolve_transformed(owner,source_selected,actual_syntax_query,receipt)
        if i is None:return dict(pole_idx=None,resonance=0.,trace=[],trace_status='no_authority',reason=reason)
        if self._trace_pin is None or self._trace_pin!=_sha([owner.w_episode_trace,owner.w_episode_trace_len]):return dict(pole_idx=None,resonance=0.,trace=[],trace_status='no_authority',reason='native_trace_changed_since_lease')
        trace_status=owner.episode_trace_status(i);trace=owner.episode_trace(i)if trace_status=='unique'else []
        self._check(owner)
        if receipt.registry_epoch!=self._scope.registry.epoch or self._trace_pin!=_sha([owner.w_episode_trace,owner.w_episode_trace_len]):return dict(pole_idx=None,resonance=0.,trace=[],trace_status='no_authority',reason='native_trace_or_scope_changed')
        return dict(pole_idx=i,resonance=res,trace=list(trace),trace_status=trace_status,reason=reason)
