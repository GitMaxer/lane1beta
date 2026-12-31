"""Detached fit-only phase trajectory atlas. No native writes, target tokens or authority.
Closed prediction consumes only first actual mesh frame, source role/path and a fixed
physical phase index. Known entity-pair prototype is a memorization control, not a
new semantic composition law. All split/counterfactual choices are fixed.
"""
from collections import defaultdict
import numpy as np
from trajectory import Episode, _validate, require, TICKS

MODES=('persistence','phase','ordered','shuffled','known_source')
SHRINK=2.0
MARGIN=.05

def _average(rows):
    require(rows,'empty prototype')
    return np.mean(np.stack(rows),axis=0,dtype=np.float64)

class PhaseAtlas:
    def __init__(self,fit):
        self.fit=tuple(fit);_validate(self.fit);self.cohort=self.fit[0].cohort;self.d=self.fit[0].state.shape[1]
        # All states are real observed FIRST-FIVE native frames. No output/readout.
        values=[np.diff(e.state,axis=0) for e in self.fit]
        self.base=_average(values);self.cap=1.25*max(float(np.linalg.norm(d)) for v in values for d in v)
        order=defaultdict(list);known=defaultdict(list);shuffle=defaultdict(list)
        # Deterministic shuffled source {role,path} label, retaining entity and phase.
        labels=[(e.role,e.path)for e in self.fit];perm=np.random.default_rng(20261230).permutation(len(labels))
        for i,(e,v) in enumerate(zip(self.fit,values)):
            order[e.role,e.path].append(v);known[e.group,e.role,e.path].append(v);shuffle[labels[int(perm[i])]].append(v)
        self.banks={}
        for name,rows in [('ordered',order),('known_source',known),('shuffled',shuffle)]:
            self.banks[name]={k:(len(v)*_average(v)+SHRINK*self.base)/(len(v)+SHRINK) for k,v in rows.items()}
        self.keys={m:frozenset(v)for m,v in self.banks.items()}
        self._groups=frozenset(e.group for e in self.fit)
    def key(self,e,m):return(e.group,e.role,e.path)if m=='known_source'else(e.role,e.path)
    def supports(self,e,m):
        return m in ('persistence','phase')or self.key(e,m)in self.keys[m]
    def hop(self,x,e,p,m):
        require(e.cohort==self.cohort and type(p)is int and 0<=p<TICKS-1 and x.shape==(self.d,)and np.isfinite(x).all(),'invalid query frame')
        if m=='persistence':return x.copy()
        if m=='phase':delta=self.base[p]
        else:
            key=self.key(e,m)
            if key not in self.banks[m]:return x.copy()
            delta=self.banks[m][key][p]
        norm=np.linalg.norm(delta)
        if norm>self.cap and norm>0:delta=delta*(self.cap/norm)
        return x+delta
    def predict(self,e,m):
        require(m in MODES and type(e)is Episode and e.cohort==self.cohort and e.state.shape[1]==self.d,'incompatible source')
        one=[];closed=[e.state[0]]
        for p in range(TICKS-1):
            one.append(self.hop(e.state[p],e,p,m));closed.append(self.hop(closed[-1],e,p,m))
        return np.stack(one),np.stack(closed[1:])

def metrics(bank,ep,m):
    rows={}
    for e in ep:
        one,roll=bank.predict(e,m);y=e.state[1:]
        rows[e.document]={'one':float(np.mean(np.sum((one-y)**2,axis=1))),'roll':float(np.mean(np.sum((roll-y)**2,axis=1)))}
    return {k:float(np.mean([v[k]for v in rows.values()]))for k in('one','roll')}|{'rows':rows,'coverage':float(np.mean([bank.supports(e,m)for e in ep]))}

def audit(fit,cal,held):
    _validate(fit,cal,held);bank=PhaseAtlas(fit)
    c={m:metrics(bank,cal,m)for m in MODES};h={m:metrics(bank,held,m)for m in MODES}
    controls=('persistence','phase','shuffled');best={k:min(controls,key=lambda m:(c[m][k],m))for k in('one','roll')};candidate=c['ordered']
    accepted=candidate['coverage']==1.0 and all(candidate[k]<(1-MARGIN)*c[best[k]][k]-1e-12 and all(row[k]<=(1+MARGIN)*c[best[k]]['rows'][key][k]+1e-12 for key,row in candidate['rows'].items())for k in best)
    # Group-specific known-source prototype is restricted to training groups and
    # is never a route to new facts; no activation even on success.
    return {'admitted':bool(accepted),'cal_best':best,'calibration':{m:{k:v for k,v in x.items()if k!='rows'}for m,x in c.items()},'held_shadow':{m:{k:v for k,v in x.items()if k!='rows'}for m,x in h.items()},'effective_held':h['ordered']['roll']if accepted and set(e.group for e in held)<=bank._groups else h['persistence']['roll'],'source_scope':'detached fit/cal/held, native physical frames only'}
