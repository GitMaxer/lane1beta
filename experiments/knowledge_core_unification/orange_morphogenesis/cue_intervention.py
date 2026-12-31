"""M24: source-qualified 64D numeric cue -> independently learned rich M.
Only candidate selection; no hidden alias ID accepted at read. A novel cue is
not evidence of a novel fact. No execution, native MESH, or output-logit access.
"""
from dataclasses import dataclass,replace,field
import numpy as np
from .intervention_geometry import _key,_pin,Prediction
from .revision_intervention import Owner
from .orthogonal_revision import OrthogonalOwner
from .local_chart_revision import LocalChartOwner

def _supported(owner):
    return type(owner) in (Owner,OrthogonalOwner,LocalChartOwner)

def _cue(v):
    if type(v) is not tuple or len(v)!=64 or any(type(x) not in (int,float) or not np.isfinite(x) or abs(x)>1e6 for x in v):raise ValueError('finite 64D cue')
    a=np.asarray(v,dtype=np.float64);n=np.linalg.norm(a)
    if n<1e-10:raise ValueError('zero cue')
    return a/n

@dataclass(frozen=True)
class CueObservation:
    group:str
    cue:tuple
    key:tuple|None
    def __post_init__(self):
        if type(self.group) is not str or not self.group or len(self.group)>128:raise ValueError('source group')
        _cue(self.cue)
        if self.key is not None:_key(self.key)
    def digest(self):return _pin(('numeric-cue.v1',self.group,self.cue,self.key))

@dataclass(frozen=True)
class CueRouter:
    owner_pin:str
    anchors:tuple
    gates:tuple
    evidence:tuple
    groups:tuple
    _seal:str|None=field(default=None,init=False,repr=False,compare=False)
    def current(self):return self._seal==self.digest()
    def theta(self):return _pin(('numeric-cue-theta.v1',self.anchors,self.gates,self.evidence,self.groups))
    def digest(self):return _pin(('cue-router.v1',self.owner_pin,self.theta()))
    def refresh(self,old,new,*,expected_old,expected_new,expected_digest):
        """Explicit generation rebind with frozen numeric cue geometry. Caller
        supplies independently trusted old/new owner pins; no source is minted.
        A removed alias remains a numeric candidate but cannot read content.
        """
        if not _supported(old) or type(new) is not type(old) or not old.current() or not new.current() or not self.current() or old.digest()!=expected_old or new.digest()!=expected_new or self.owner_pin!=expected_old or self.digest()!=expected_digest:
            raise ValueError('trusted current generation')
        if old.width!=new.width or new.epoch<old.epoch or not set(old.inventory)<=set(new.inventory) or not set(old.retired)<=set(new.retired) or set(self.groups).intersection(g for g,p in new.inventory):
            raise ValueError('generation lineage mismatch')
        return _issue(replace(self,owner_pin=expected_new))
    def route(self,point):
        q=_cue(point)
        if not self.current() or not self.anchors:return None
        scores=np.asarray([v for k,v in self.anchors])@q;order=np.argsort(-scores,kind='stable');i=int(order[0]);k=self.anchors[i][0]
        if len(order)>1 and scores[i]-scores[order[1]]<.08:return None
        t=dict(self.gates).get(k)
        return k if t is not None and scores[i]>=t else None
    def read(self,owner,points,*,expected_digest,expected_owner):
        if not _supported(owner) or not owner.current() or not self.current() or owner.digest()!=expected_owner or expected_owner!=self.owner_pin or self.digest()!=expected_digest:return Prediction('foreign_generation',None)
        if type(points) is not tuple or not 1<=len(points)<=8:raise ValueError('bounded numeric cue matrix')
        keys=tuple(self.route(p) for p in points)
        if any(k is None for k in keys):return Prediction('unknown',None)
        out=owner.predict(keys,expected_digest=expected_owner)
        if out.vector is None:return out
        return Prediction('candidate',out.vector,tuple(sorted(set(out.source_pins+self.evidence))))

def fit(owner,fr,cr,*,expected_owner):
    if not _supported(owner) or not owner.current() or owner.digest()!=expected_owner:raise ValueError('current geometry owner required')
    fr,cr=tuple(fr),tuple(cr);allrows=fr+cr
    if not fr or not cr or len(allrows)>4096 or any(type(r) is not CueObservation for r in allrows):raise ValueError('bounded independent cue observations')
    ids={r.group for r in allrows}
    if len(ids)!=len(allrows) or ids.intersection(g for g,p in owner.inventory):raise ValueError('source group overlap')
    allowed={a.key for a in owner.active_aliases()}
    if any(r.key is not None and r.key not in allowed for r in allrows):raise ValueError('unqualified alias')
    return _fit_anchors(fr,cr,expected_owner=expected_owner)

def _fit_anchors(fr,cr,*,expected_owner):
    # Private numerical stage: caller must validate current owner and source
    # groups before issuing a typed read wrapper.
    allrows=fr+cr;ids={r.group for r in allrows}
    groups={}
    for r in fr:
        if r.key is not None:groups.setdefault(r.key,[]).append(_cue(r.cue))
    anchors=[]
    for k,data in sorted(groups.items()):
        if len(data)<3:continue
        mean=np.mean(data,axis=0);norm=np.linalg.norm(mean)
        if norm>1e-10:anchors.append((k,tuple(map(float,mean/norm))))
    if not anchors:return _issue(CueRouter(expected_owner,(),(),(),()))
    keys=[k for k,v in anchors];mat=np.asarray([v for k,v in anchors]);positive={k:[] for k in keys};negative={k:[] for k in keys}
    for r in cr:
        scores=mat@_cue(r.cue);order=np.argsort(-scores,kind='stable');i=int(order[0]);k=keys[i];s=float(scores[i])
        if len(order)>1 and s-float(scores[order[1]])<.08:continue
        (positive if r.key==k else negative)[k].append(s)
    gates=[]
    for k in keys:
        # Require two separately declared CAL positives above every CAL
        # incorrect winner; keep coverage selective, not perfect by design.
        t=max(.75,np.nextafter(max(negative[k],default=-1.),np.inf))
        if sum(s>=t for s in positive[k])>=2:gates.append((k,float(t)))
    return _issue(CueRouter(expected_owner,tuple(anchors),tuple(gates),tuple(sorted(r.digest() for r in allrows)),tuple(sorted(ids))))


def _issue(router):
    object.__setattr__(router,"_seal",router.digest());return router
