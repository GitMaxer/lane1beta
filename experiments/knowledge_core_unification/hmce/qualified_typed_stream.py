"""Experimental typed-first adaptive stream with current literal input evidence.

This wrapper binds a known, uniquely observed categorical type to the *cue*
identity via existing UKC and HMCE atlas receipts. Dynamic space discovery runs
inside that class; unknown, conflicting, stale or multi-type input abstains.
The entire episode is invalidated on source revocation/revision. Group IDs are
externally declared, not authentication. No output authority or native hook.
"""
from __future__ import annotations
from dataclasses import dataclass
from hashlib import sha256
from .source_typed_perception import source_signal
from .typed_space_bank import TypedSpaceBank,TypedTrace
from .discovery import Trace,MAX_STEPS,MAX_TRACES
from .operators import Prediction

@dataclass(frozen=True,eq=False)
class InputTypeReceipt:
    owner:object
    cue:object
    category:str
    binding:object
    evidence:object
    groups:tuple[str,...]

@dataclass(frozen=True)
class _Window:
    receipts:tuple
    calibration:bool

class QualifiedTypedStream:
    def __init__(self,bridge,scope,source_role,answer_role,axis,allowed,*,max_windows=MAX_TRACES):
        from typed_view import TypedKnowledgeView
        if (type(bridge) is not TypedKnowledgeView or type(allowed) is not tuple or not 1<=len(allowed)<=16 or len(set(allowed))!=len(allowed) or any(type(k) is not str or not k or len(k.encode('utf8'))>256 for k in allowed) or source_role not in bridge.core.roles or answer_role not in bridge.core.roles or source_role==answer_role or type(axis) is not str or not axis or type(max_windows) is not int or not 1<=max_windows<=MAX_TRACES):
            raise ValueError('bounded exact local typed stream schema')
        bridge.atlas.allocation(bridge.owner)
        self.bridge,self.scope,self.source_role,self.answer_role,self.axis,self.allowed,self.max_windows=bridge,scope,source_role,answer_role,axis,allowed,max_windows
        self._windows=();self._cache=None

    def qualify(self,cue):
        from knowledge_core import Cue
        b=self.bridge
        if type(cue) is not Cue or cue.role!=self.source_role:raise ValueError('observed non-target input role required')
        source_signal(b.core,self.scope,(cue,),self.answer_role)
        binding=b._bindings.get(cue.identity)
        if not b._valid(binding):raise ValueError('current exact input identity witness required')
        state=b.atlas.category(b.owner,binding.anchor,self.axis)
        positive=[x for x in state.labels if x.status=='observed']
        if state.status!='observed' or len(positive)!=1 or positive[0].label not in self.allowed or len(positive[0].present_groups)<2:
            raise ValueError('one type with two declared independent groups required')
        c=positive[0]
        # Source cue and type evidence are separate, but both must be fresh.
        groups=tuple(sorted(set(r[1] for r in cue.witnesses)|set(c.present_groups)))
        return InputTypeReceipt(self,cue,c.label,binding,state,groups)

    def current(self,r):
        if type(r) is not InputTypeReceipt or r.owner is not self:return False
        try:f=self.qualify(r.cue)
        except (ValueError,KeyError):return False
        return f.binding is r.binding and f.category==r.category and f.evidence==r.evidence and f.groups==r.groups

    def _build(self,windows):
        valid=tuple(all(self.current(r)for r in w.receipts)for w in windows)
        # Every read first revalidates exact receipt identity and entire type
        # evidence, even on a cache hit. The cached graph is only a prediction.
        key=(windows,valid)
        if self._cache is not None and key==self._cache[0]:return self._cache[1:]
        groups=set();f=[];c=[];stale=[]
        for w,ok in zip(windows,valid,strict=True):
            if not ok:stale.append(tuple(r.cue.query_id for r in w.receipts));continue
            gs={g for r in w.receipts for g in r.groups}
            if gs&groups:raise ValueError('source groups repeated across episode windows')
            groups.update(gs)
            ids=tuple((r.cue.query_id,r.cue.identity,r.cue.witnesses)for r in w.receipts)
            identifier=sha256(repr(ids).encode('utf8')).hexdigest()
            vectors=tuple(source_signal(self.bridge.core,self.scope,(r.cue,),self.answer_role)[1]for r in w.receipts)
            typed=TypedTrace(w.receipts[0].category,Trace(identifier,vectors))
            (c if w.calibration else f).append(typed)
        graph=TypedSpaceBank(tuple(f),tuple(c),max_types=len(self.allowed));self._cache=key,graph,tuple(stale)
        return graph,tuple(stale)

    def extend(self,episodes,*,calibration=False):
        if type(episodes) is not tuple or not episodes or type(calibration) is not bool or len(self._windows)+len(episodes)>self.max_windows:raise ValueError('bounded episode batch')
        staged=list(self._windows)
        for ep in episodes:
            if type(ep) is not tuple or not 1<=len(ep)<=MAX_STEPS:raise ValueError('bounded complete typed episode')
            proof=tuple(self.qualify(c)for c in ep)
            if len({r.category for r in proof})!=1 or len({r.cue.query_id for r in proof})!=len(proof):raise ValueError('source-typed episode requires one category and distinct observed frames')
            staged.append(_Window(proof,calibration))
        self._build(tuple(staged));self._windows=tuple(staged)

    @property
    def stale(self):return self._build(self._windows)[1]
    @property
    def spaces(self):return self._build(self._windows)[0].spaces
    def predict(self,cue,steps=1):
        try:r=self.qualify(cue)
        except (ValueError,KeyError):return Prediction('input_type_unqualified')
        _,x=source_signal(self.bridge.core,self.scope,(cue,),self.answer_role)
        return self._build(self._windows)[0].predict(r.category,x,steps)
