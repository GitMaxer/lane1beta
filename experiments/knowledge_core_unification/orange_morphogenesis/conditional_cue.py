"""M44 actual numeric 64D cue route to typed conditional effect chart. The raw
before-state is a separate observed conditioning vector, not target ID. Same
source-owner proof and conservative input support. No generic duck typing or
unconditional CueRouter read of a conditional owner.
"""
from dataclasses import dataclass,field,replace
from .intervention_geometry import _pin,Prediction
from .cue_intervention import CueObservation,CueRouter,_fit_anchors,_issue as issue_numeric
from .cue_support import _tighten
from .conditional_chart import ConditionalOwner

@dataclass(frozen=True)
class ConditionalCue:
    numeric:CueRouter
    _seal:str|None=field(default=None,init=False,repr=False,compare=False)
    def theta(self):return self.numeric.theta()
    def digest(self):return _pin(('conditional-cue.v1',self.numeric.digest()))
    def current(self):return self._seal==self.digest() and self.numeric.current()
    def read(self,owner,cue,before,*,expected_owner,expected_digest):
        if type(owner)is not ConditionalOwner or not owner.current() or owner.digest()!=expected_owner or self.numeric.owner_pin!=expected_owner or not self.current() or self.digest()!=expected_digest:return Prediction('foreign_generation',None)
        key=self.numeric.route(cue)
        if key is None:return Prediction('unknown',None)
        out=owner.predict(key,before,expected_digest=expected_owner)
        if out.vector is None:return out
        return Prediction('candidate',out.vector,tuple(sorted(set(out.source_pins+self.numeric.evidence))))
    def refresh(self,old,new,*,expected_old,expected_new,expected_digest):
        if type(old)is not ConditionalOwner or type(new)is not ConditionalOwner or not old.current() or not new.current() or not self.current() or self.numeric.owner_pin!=expected_old or old.digest()!=expected_old or new.digest()!=expected_new or self.digest()!=expected_digest:raise ValueError('trusted current conditional cue')
        if old.width!=new.width or new.epoch<old.epoch or not set(old.inventory)<=set(new.inventory) or not set(old.retired)<=set(new.retired) or set(self.numeric.groups).intersection(g for g,p in new.inventory):raise ValueError('conditional lineage mismatch')
        return _issue(replace(self,numeric=issue_numeric(replace(self.numeric,owner_pin=expected_new))))


def fit(owner,fr,cr,*,expected_owner):
    if type(owner)is not ConditionalOwner or not owner.current() or owner.digest()!=expected_owner:raise ValueError('trusted conditional owner')
    fr,cr=tuple(fr),tuple(cr);allrows=fr+cr
    if not fr or not cr or len(allrows)>4096 or any(type(r)is not CueObservation for r in allrows):raise ValueError('bounded cue observations')
    groups={r.group for r in allrows};allowed={a.key for a in owner.active_aliases()}
    if len(groups)!=len(allrows) or groups.intersection(g for g,p in owner.inventory) or any(r.key is not None and r.key not in allowed for r in allrows):raise ValueError('qualified source and no group overlap')
    return _issue(ConditionalCue(_tighten(_fit_anchors(fr,cr,expected_owner=expected_owner),cr)))


def _issue(c):object.__setattr__(c,'_seal',c.digest());return c
