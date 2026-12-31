"""M32 incremental cue banks over explicitly supported source-local owners.
Old anchor/gate theta never recalculated. Cross-bank contradictions and observed
collision neighborhoods explicitly abstain; source proofs only selected bank.
Empirical collision cap, not guarantee about unobserved numerical collisions.
"""
from dataclasses import dataclass,field,replace
import numpy as np
from .intervention_geometry import _pin,Prediction
from .cue_intervention import CueRouter,CueObservation,_cue,_supported
from .cue_support import fit_support

@dataclass(frozen=True)
class BankedCue:
    owner_pin:str
    banks:tuple
    vetoes:tuple=()
    _seal:str|None=field(default=None,init=False,repr=False,compare=False)
    def theta(self):return _pin(('banked-cue-theta.v1',tuple(b.theta() for b in self.banks),self.vetoes))
    def digest(self):return _pin(('banked-cue.v1',self.owner_pin,self.theta()))
    def current(self):return self._seal==self.digest() and all(type(b)is CueRouter and b.current() and b.owner_pin==self.owner_pin for b in self.banks)
    @classmethod
    def start(cls,router,*,expected_digest):
        if type(router)is not CueRouter or not router.current() or router.digest()!=expected_digest:raise ValueError('trusted cue bank')
        return _issue(cls(router.owner_pin,(router,)))
    def refresh(self,old,new,*,expected_old,expected_new,expected_digest):
        if not self.current() or expected_digest!=self.digest() or self.owner_pin!=expected_old:raise ValueError('trusted banked cue')
        banks=tuple(b.refresh(old,new,expected_old=expected_old,expected_new=expected_new,expected_digest=b.digest()) for b in self.banks)
        return _issue(replace(self,owner_pin=expected_new,banks=banks))
    def _choice(self,p):
        q=_cue(p)
        if not self.current():return None
        if any(float(np.asarray(v)@q)>=.99 for v,proof in self.vetoes):return None
        choices=[(b.route(p),b) for b in self.banks];choices=[(k,b) for k,b in choices if k is not None]
        if len(choices)!=1:return None
        return choices[0]
    def extend(self,owner,fr,cr,*,expected_owner,expected_digest):
        if not self.current() or self.digest()!=expected_digest or not _supported(owner) or not owner.current() or owner.digest()!=expected_owner or expected_owner!=self.owner_pin:raise ValueError('trusted current cue owner')
        fr,cr=tuple(fr),tuple(cr);allrows=fr+cr
        if len(self.banks)>=32 or not allrows or any(type(r)is not CueObservation for r in allrows):raise ValueError('bounded cue bank')
        old_groups={g for b in self.banks for g in b.groups};new_groups={r.group for r in allrows}
        if old_groups&new_groups or len(new_groups)!=len(allrows):raise ValueError('cross-bank source overlap')
        old_keys={k for b in self.banks for k,v in b.anchors};new_keys={r.key for r in fr if r.key is not None}
        if not new_keys or new_keys&old_keys:raise ValueError('explicit new alias bank required')
        new=fit_support(owner,fr,cr,expected_owner=expected_owner)
        # Cross-calibration on NEW points which incorrectly admit an old alias
        # and OLD points which incorrectly admit a new alias. Known ambiguous
        # point plus narrow neighborhood is quarantined, not overwritten.
        veto=list(self.vetoes)
        for r in cr:
            if r.key is None:continue
            choices=[b.route(r.cue) for b in self.banks+(new,)];bad=[k for k in choices if k is not None and k!=r.key]
            if bad:veto.append((tuple(map(float,_cue(r.cue))),r.digest()))
        return _issue(replace(self,banks=self.banks+(new,),vetoes=tuple(veto)))
    def read(self,owner,points,*,expected_digest,expected_owner):
        if not self.current() or self.digest()!=expected_digest or not _supported(owner) or not owner.current() or owner.digest()!=expected_owner or expected_owner!=self.owner_pin:return Prediction('foreign_generation',None)
        if type(points)is not tuple or not 1<=len(points)<=8:raise ValueError('bounded numeric cue matrix')
        choices=[self._choice(p) for p in points]
        if any(r is None for r in choices):return Prediction('unknown',None)
        out=owner.predict(tuple(k for k,b in choices),expected_digest=expected_owner)
        if out.vector is None:return out
        pins=set(out.source_pins)
        for k,b in choices:pins.update(b.evidence)
        return Prediction('candidate',out.vector,tuple(sorted(pins)))


def _issue(model):object.__setattr__(model,'_seal',model.digest());return model
