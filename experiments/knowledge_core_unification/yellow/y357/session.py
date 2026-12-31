"""Explicit live experimental M session; no caller-supplied physical features."""
from __future__ import annotations
import weakref
from threading import RLock
import numpy as np
from experiments.knowledge_core_unification.global_merge.native_memory_response import interact
from ziwago.organism.trainer_handoff import data_sha256
from ..y286.bridge import qualified
from ..y276.bank import canonical,digest
from ..y295.native import pack
from ..y313.native import address
from ..y338.gateway import CurrentM
from ..y354.capture import current_feature


class Session:
    """Single-thread live owner. Source route is explicit, never a lexical inference."""
    def __init__(self, core, memory):
        c=core.moe_cortex
        if getattr(core,'_evaluation_depth',0) or (c.n_columns,c.neurons_per_column)!=(2,128):
            raise ValueError('unsupported owner or evaluation')
        if not hasattr(core,'external_scco_epoch'):
            core.external_scco_epoch=0
        self._epoch=core.external_scco_epoch
        self._owner=weakref.ref(core)
        self._components=tuple(weakref.ref(x) for x in (c,core.chemistry,core._require_life()))
        self._next=int(core.chemistry.tick)+1
        self._lock=RLock()
        self._memory=memory
        self._native=data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
        self._M=CurrentM(memory,self._native)
        self._check(core)

    @property
    def root(self):
        return self._M.root

    @property
    def state(self):
        with self._lock:
            self._check(self._owner())
            return self._M.state

    def _check(self,core):
        if core is None or core is not self._owner() or self._epoch!=getattr(core,'external_scco_epoch',None):
            raise ValueError('foreign or restored native owner')
        if any(ref() is not obj for ref,obj in zip(self._components,(core.moe_cortex,core.chemistry,core._require_life()),strict=True)):
            raise ValueError('native component replaced')
        if getattr(core,'_evaluation_depth',0) or any(bool(getattr(core,flag,False)) for flag in ('learning_enabled','online_learning_enabled','dialogue_writes_enabled','external_online_learning_allowed')) or core.life.learning_enabled or core.spiking_language_loop.learning_enabled:
            raise ValueError('requires explicit nonlearning physiology outside evaluation')
        if self._next!=int(core.chemistry.tick)+1 or self._next!=int(core.moe_cortex.global_clock_tick)+1:
            raise ValueError('native clock discontinuity')

    def _proof(self,key,proof,pins):
        p,q=qualified(self._memory,key)
        if p!=proof or canonical(q)!=canonical(pins):
            raise ValueError('source proof')
        return p,q

    def refresh(self,memory):
        with self._lock:
            self._check(self._owner())
            result=self._M.refresh(memory)
            self._memory=memory
            return result

    @staticmethod
    def _arr(t):
        return t.detach().cpu().contiguous().numpy().copy()

    def present(self,core,key,text,proof,pins,*,expected_root,acquire,ticks=4):
        import torch
        with self._lock:
            self._check(core)
            if type(ticks) is not int or not 1<=ticks<=8 or type(acquire) is not bool or not isinstance(text,str) or not text:
                raise ValueError('bounded presentation')
            self._M._current()
            if expected_root!=self.root:
                raise ValueError('stale M root')
            key=tuple(key)
            p,q=self._proof(key,proof,pins)
            if not acquire and not any(e.key==key and e.proof==p for e in self._M._events):
                raise ValueError('source not admitted')
            ids=list(map(int,core.encode_text(text)))
            cue=self._arr(core.compute_stimulus_vec64(ids)).reshape(64).astype(float)
            x=interact(cue,address(key),.75)
            a=torch.as_tensor(x,dtype=core.moe_cortex.w_router.dtype,device=core.moe_cortex.w_router.device)
            rows=[];first=None;feature=None;physical=None
            c=core.moe_cortex
            had=hasattr(c,'capture_zone_basal_compartment');old=getattr(c,'capture_zone_basal_compartment',None)
            try:
                c.capture_zone_basal_compartment=True
                for _ in range(ticks):
                    self._check(core)
                    out=core._single_tick_cortical_step(a,hippocampal_learning_override=False)
                    if len(out.zone_event_frames)!=1:
                        raise ValueError('one native source frame required')
                    f=out.zone_event_frames[0]
                    if f.chemistry is None or not(self._next==f.tick_id==f.chemistry.tick_id==core.chemistry.tick==c.global_clock_tick):
                        raise ValueError('physical frame clock mismatch')
                    self._next+=1
                    raw=self._arr(f.mesh_activity)
                    src=self._arr(f.mesh_final_source)
                    if raw.shape!=src.shape or raw.shape!=(1,128) or not np.isfinite(raw).all() or not np.array_equal(src==-1,raw==0):
                        raise ValueError('physical source/activity mismatch')
                    v=current_feature(f)
                    witness=dict(tick=int(f.tick_id),active=list(f.active_zone_ids),
                        basal={str(i):pack(self._arr(t)) for i,t in sorted(f.basal_compartment_by_zone.items())},
                        raw=pack(raw),sources=pack(src,'<i4'),spikes=pack(self._arr(f.spikes_by_zone)))
                    rows.append(witness)
                    if first is None and v is not None:
                        first=len(rows)-1;feature=v.copy()
                        physical=digest(canonical([self._native,self._epoch,key,p,q,ids,pack(x),witness]))
            finally:
                if had:c.capture_zone_basal_compartment=old
                else:del c.capture_zone_basal_compartment
            self._check(core)
            self._M._current()
            self._proof(key,proof,pins)
            if expected_root!=self.root:
                raise ValueError('M changed during presentation')
            prediction=None
            if feature is not None:
                if acquire:
                    self._M.admit(key,p,q,rows[first]['tick'],physical,feature,expected_root=expected_root)
                else:
                    prediction=self._M.predict(key,feature,self._M.issue()).tolist()
            return dict(epoch=self._epoch,key=list(key),proof=p,pins=q,ids=ids,cue_input=pack(cue),input=pack(x),
                        rows=rows,first=first,physical=physical,root=self.root,prediction=prediction,
                        feature=None if feature is None else pack(feature,'<f8'),acquire=acquire)
