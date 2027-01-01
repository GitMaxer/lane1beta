"""Transactional deep enrollment: candidate operator never source truth.
Fit/cal on actual explicit source selection, protect independent current
old/new guard evidence before retiring previously qualified access law.
"""
from dataclasses import dataclass
import numpy as np
import itertools
from ..hkb.contract import require
from ..purple_hkb_deep_law_jan01.models import select,CAL_MAE,CAL_MAX,spec_bytes
from ..purple_hkb_deep_law_jan01.histories import FEATURES
from ..purple_hkb_fast_tape_jan01.tape import stamp_event
from .enrollment import actual_reconstruct,selected,pin,PACK_BUILD_WORKSPACE
from .packed import PackedLaw

@dataclass(frozen=True,slots=True)
class Guard:
    observer:object
    members:tuple
    feature:int
    source:object
    @classmethod
    def make(cls,observer,members,feature):
        require(type(members)is tuple and 12<=len(members)<=128 and tuple(sorted(set(members)))==members and feature in FEATURES,'bounded separate actual guard')
        p=pin(observer);actual_reconstruct(observer,members);require(pin(observer)==p,'actual guard changed')
        return cls(observer,members,feature,p)
    def current(self):
        try:return type(self.members)is tuple and 12<=len(self.members)<=128 and all(type(k)is str for k in self.members) and tuple(sorted(set(self.members)))==self.members and type(self.feature)is int and self.feature in FEATURES and pin(self.observer)==self.source
        except (ValueError,TypeError,AttributeError):return False
    def panel(self,fit_observer,selection):
        require(self.current()and self.observer.owner._owner is not fit_observer.owner._owner and self.observer.owner._owner.namespace!=fit_observer.owner._owner.namespace,'independent guard source authority')
        r=actual_reconstruct(self.observer,self.members);idx=FEATURES.index(self.feature);xs=[];ys=[];groups=set();ents=set();cells=set()
        for k,c in sorted(r.items()):
            require(c.alphas[idx]is not None and c.cell not in cells and c.cell not in selection.cells,'independent guard cell/source evidence')
            xs.append(c.cell);ys.append(c.alphas[idx]);cells.add(c.cell);groups.update(c.groups)
            for e in c.events:
                st=stamp_event(self.observer.owner,e);require(st is not None,'independent current guard event');ents.update((st.row.left,st.row.right))
        require(not any(g in selection.groups for g in groups)and not any(e in selection.entities for e in ents),'independent guard source groups/entities')
        require(self.current(),'guard source changed')
        return np.array(xs,dtype=int),np.array(ys,dtype=float),groups,ents,cells

def evaluate(spec,support,x,y):
    mask=np.array([all(int(z) in v for z,v in zip(row,support,strict=True))for row in x],dtype=bool)
    p=spec.predict(x[mask]);valid=np.isfinite(p)&(p>=0)&(p<=1);e=np.abs(p[valid]-y[mask][valid]);n=int(valid.sum())
    return dict(available=n,total=len(x),mae=float(e.mean())if n else None,max=float(e.max())if n else None,
                qualified=n==len(x)and float(e.mean())<=CAL_MAE and float(e.max())<=CAL_MAX)

@dataclass(frozen=True,slots=True)
class Proposal:
    old:object
    source:object
    old_guard:object
    new_guard:object
    members:tuple
    spec:object
    selection_semantic:str|None
    selection_provenance:str|None
    metrics:dict
    admissible:bool

class Manager:
    def __init__(self,law):
        require(type(law)is PackedLaw and law.current(),'genuine active packed operator');self.law=law;self._pending=None;self._pending_snapshot=None
    def _guards(self,spec,q,old_guard,new_guard):
        require(type(old_guard)is Guard and type(new_guard)is Guard and old_guard.feature==new_guard.feature==self.law.feature,'independent typed old/new guards')
        a,b,ag,ae,ac=old_guard.panel(self.law.observer,q);x,y,xg,xe,xc=new_guard.panel(self.law.observer,q)
        require(not(ac&xc or ag&xg or ae&xe),'old/new independent guard provenance')
        old=evaluate(self.law.spec,self.law.selection.support,a,b);new_old=evaluate(spec,q.support,a,b)
        baseline=evaluate(self.law.spec,self.law.selection.support,x,y);new=evaluate(spec,q.support,x,y)
        # Existing old actual guard must already be qualified; no hiding
        # old degradation in newly supported rows or average improvement.
        grid=np.array(list(itertools.product(*self.law.selection.support)),dtype=int);a0=self.law.spec.predict(grid);b0=spec.predict(grid)
        diff=float(np.max(np.abs(a0-b0))) if np.isfinite(a0).all() and np.isfinite(b0).all() else float('inf')
        protect=bool(old['qualified'] and new_old['qualified'] and new_old['max']<=old['max']+.001 and new_old['mae']<=old['mae']+.0005 and diff<=1e-6)
        improve=bool(new['qualified']and (baseline['available']<new['available'] or (baseline['max']is not None and new['max']<baseline['max']-1e-6)))
        return dict(old_baseline=old,old_candidate=new_old,new_baseline=baseline,new_candidate=new,protected_old=protect,old_supported_grid=len(grid),max_old_operator_difference=diff if np.isfinite(diff)else None,new_gain=improve,guard_pass=protect and improve)
    def propose(self,members,old_guard,new_guard,seed,*,fit_budget,cal_budget):
        old=self.law;require(old.current()and type(members)is tuple and set(old.members)<=set(members),'current existing enrollment must be preserved')
        require(type(fit_budget)is int and type(cal_budget)is int and fit_budget>=0 and cal_budget>=0,'bounded explicit consolidation budget')
        q,data=selected(old.observer,old.feature,members,independent=True,metadata_cap=PACK_BUILD_WORKSPACE)
        require(0<=q.fit_count-old.selection.fit_count<=fit_budget and 0<=q.cal_count-old.selection.cal_count<=cal_budget,'actual training enrollment budget')
        # Guards are never fitted or used to select the model family/rank.
        fx,fy=data['fit'];cx,cy=data['validate'];spec,report=select(old.spec.family,fx,fy,cx,cy,seed)
        if spec is None or not report['admitted']:
            p=Proposal(old,pin(old.observer),old_guard,new_guard,members,None,q.semantic,q.provenance,dict(fit_qualified=False,reason='fit/cal candidate not qualified'),False)
        else:
            require(spec_bytes(spec)<=4096,'bounded candidate model');metrics=self._guards(spec,q,old_guard,new_guard);metrics['fit_qualified']=True
            p=Proposal(old,pin(old.observer),old_guard,new_guard,members,spec,q.semantic,q.provenance,metrics,bool(metrics['guard_pass']))
        require(old.current(),'prior actual source changed during proposal')
        self._pending=p;self._pending_snapshot=(p.spec,p.members,p.selection_semantic,p.selection_provenance,p.admissible);return p
    def commit(self,p):
        old=self.law
        require(type(p)is Proposal and p is self._pending and p.old is old and p.admissible and p.spec is not None and self._pending_snapshot==(p.spec,p.members,p.selection_semantic,p.selection_provenance,p.admissible),'actual separately qualified proposal only')
        require(old.current()and pin(old.observer)==p.source and p.old_guard.current()and p.new_guard.current(),'old/guard source changed: explicit new proposal')
        q,_=selected(old.observer,old.feature,p.members,independent=True,metadata_cap=PACK_BUILD_WORKSPACE)
        require((q.semantic,q.provenance)==(p.selection_semantic,p.selection_provenance),'actual candidate enrollment changed')
        metrics=self._guards(p.spec,q,p.old_guard,p.new_guard);require(metrics['guard_pass'],'independent current guard no longer passes')
        candidate=PackedLaw._build(old.observer,old.feature,p.members,p.spec,old.serial+1)
        require(old.current()and p.old_guard.current()and p.new_guard.current()and candidate.current(),'source changed before operator admission')
        old.retire('explicit protected consolidation');self.law=candidate;self._pending=None;self._pending_snapshot=None
        return candidate,metrics
