"""M37: source-disjoint empirical composition risk from independent UQ sensor
observations. Pair-difference products estimate covariance trace/Frobenius
without a D×D covariance matrix. No distribution-free guarantee or real-world
source authentication; risk is a selective candidate gate. Exact current owner
and alias proof required, changed calibration retired on refresh.
"""
from dataclasses import dataclass,field,replace
from collections import Counter
import numpy as np
from .intervention_geometry import _pin,_key,Observation,Prediction
from .cue_intervention import _supported

@dataclass(frozen=True)
class Record:
    key:tuple
    proof:tuple
    mean:tuple
    diffs:tuple
    source_pins:tuple
    count:int

@dataclass(frozen=True)
class RiskLedger:
    owner_pin:str
    width:int
    records:tuple=()
    groups:tuple=()
    _seal:str|None=field(default=None,init=False,repr=False,compare=False)
    def digest(self):return _pin(('composition-risk.v1',self.owner_pin,self.width,tuple((r.key,r.proof,r.mean,r.diffs,r.source_pins,r.count) for r in self.records),self.groups))
    def current(self):return self._seal==self.digest()
    @classmethod
    def start(cls,owner,*,expected_owner):
        if not _supported(owner) or not owner.current() or owner.digest()!=expected_owner:raise ValueError('trusted current owner')
        return _issue(cls(expected_owner,owner.width))
    def _verify(self,owner,expected_owner,expected_ledger):
        return self.current() and self.digest()==expected_ledger and _supported(owner) and owner.current() and owner.digest()==expected_owner and expected_owner==self.owner_pin
    def add(self,owner,key,rows,*,expected_owner,expected_ledger):
        if not self._verify(owner,expected_owner,expected_ledger):raise ValueError('trusted risk generation')
        _key(key);rows=tuple(rows)
        if not 8<=len(rows)<=128 or len(rows)%2 or any(type(r)is not Observation or r.key!=key or len(r.before)!=self.width for r in rows):raise ValueError('bounded even independent UQ groups')
        groups={r.group for r in rows}
        if len(groups)!=len(rows) or groups.intersection(self.groups) or groups.intersection(g for g,p in owner.inventory):raise ValueError('source overlap')
        if any(r.key==key for r in self.records):raise ValueError('already calibrated')
        p=owner.predict((key,),expected_digest=expected_owner)
        if p.vector is None:raise ValueError('unknown alias cannot calibrate')
        x=np.asarray([r.delta() for r in rows]);err=x-np.asarray(p.vector);mean=err.mean(axis=0);diff=(x[::2]-x[1::2])/np.sqrt(2.)
        r=Record(key,p.source_pins,tuple(map(float,mean)),tuple(tuple(map(float,v)) for v in diff),tuple(sorted(v.digest() for v in rows)),len(rows))
        return _issue(replace(self,records=tuple(sorted(self.records+(r,),key=lambda v:v.key)),groups=tuple(sorted(set(self.groups)|groups))))
    def refresh(self,old,new,*,expected_old,expected_new,expected_ledger):
        if not self._verify(old,expected_old,expected_ledger) or type(new)is not type(old) or not new.current() or new.digest()!=expected_new or new.width!=old.width or new.epoch<old.epoch or not set(old.inventory)<=set(new.inventory) or not set(old.retired)<=set(new.retired) or set(self.groups).intersection(g for g,p in new.inventory):raise ValueError('trusted lineage refresh')
        rows=[]
        for r in self.records:
            a=old.predict((r.key,),expected_digest=expected_old);b=new.predict((r.key,),expected_digest=expected_new)
            if a.vector is not None and a==b and a.source_pins==r.proof:rows.append(r)
        return _issue(replace(self,owner_pin=expected_new,records=tuple(rows)))
    def measure(self,owner,keys,*,expected_owner,expected_ledger):
        if not self._verify(owner,expected_owner,expected_ledger):return None
        if type(keys)is not tuple or not 1<=len(keys)<=8:raise ValueError('bounded composition')
        for k in keys:_key(k)
        table={r.key:r for r in self.records};counts=Counter(keys)
        if any(k not in table for k in counts):return None
        mean=np.zeros(self.width);groups=[];pins=set();trace=0.
        for k,c in counts.items():
            r=table[k];a=owner.predict((k,),expected_digest=expected_owner)
            if a.vector is None or a.source_pins!=r.proof:return None
            mean+=c*np.asarray(r.mean);d=np.asarray(r.diffs);w=c*c/r.count;trace+=w*float(np.mean(np.sum(d*d,axis=1)));groups.append((d,w));pins.update(r.source_pins)
        norm2=float(mean@mean);bias2=norm2-trace;tr_cov2=0.;mahal=0.
        for i,(d,w) in enumerate(groups):
            cross=(d@d.T)**2;tr_cov2+=w*w*float((cross.sum()-np.trace(cross))/(len(d)*(len(d)-1)));mahal+=w*float(np.mean((d@mean)**2))
            for f,v in groups[:i]:tr_cov2+=2*w*v*float(np.mean((d@f.T)**2))
        variance_iso=2*trace*trace/self.width+4*trace*max(bias2,0.)/self.width
        variance_pair=2*max(tr_cov2,0.)+4*max(mahal,0.)
        return dict(point=np.sqrt(max(bias2,0.)),iso=np.sqrt(max(bias2+2.5*np.sqrt(max(variance_iso,0.)),0.)),pair=np.sqrt(max(bias2+2.5*np.sqrt(max(variance_pair,variance_iso,0.)),0.)),raw=np.sqrt(norm2),source_pins=tuple(sorted(pins)))
    def read(self,owner,keys,*,expected_owner,expected_ledger,method='pair',limit=.15):
        if method not in ('point','iso','pair','raw') or not 0<limit<=1:raise ValueError('bounded risk gate')
        if not self._verify(owner,expected_owner,expected_ledger):return Prediction('foreign_generation',None)
        m=self.measure(owner,keys,expected_owner=expected_owner,expected_ledger=expected_ledger)
        if m is None or m[method]>limit:return Prediction('uncertain',None)
        p=owner.predict(keys,expected_digest=expected_owner)
        if p.vector is None:return p
        return Prediction('candidate',p.vector,tuple(sorted(set(p.source_pins+m['source_pins']))))


def _issue(ledger):object.__setattr__(ledger,'_seal',ledger.digest());return ledger
