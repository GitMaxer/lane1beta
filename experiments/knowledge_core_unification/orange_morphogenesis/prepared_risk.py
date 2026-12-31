"""M40 immutable exact batch risk snapshot. Independent trusted current owner
and risk ledger receipts required on each batch, not a bypass of revocation.
Amortize full generation checks and cache pair covariance scalar products.
No approximation or different statistical assumption from M37.
"""
from dataclasses import dataclass,field
from collections import Counter
import numpy as np
from .intervention_geometry import _pin,_key
from .composition_risk import RiskLedger

@dataclass(frozen=True)
class PreparedRisk:
    owner_pin:str
    ledger_pin:str
    width:int
    records:tuple
    _seal:str|None=field(default=None,init=False,repr=False,compare=False)
    def digest(self):return _pin(('prepared-risk.v1',self.owner_pin,self.ledger_pin,self.width,self.records))
    def measure_many(self,queries,*,expected_owner,expected_ledger,expected_plan):
        if type(queries)is not tuple or not 1<=len(queries)<=4096:raise ValueError('bounded risk batch')
        actual=self.digest()
        if self._seal!=actual or actual!=expected_plan or self.owner_pin!=expected_owner or self.ledger_pin!=expected_ledger:return (None,)*len(queries)
        table={};cache={}
        for k,r,d,pins,count in self.records:
            d=np.asarray(d);cross=(d@d.T)**2;diag=float((cross.sum()-np.trace(cross))/(len(d)*(len(d)-1)));trace=float(np.mean(np.sum(d*d,axis=1)));table[k]=(np.asarray(r),d,pins,count,diag,trace)
        out=[]
        for ks in queries:
            if type(ks)is not tuple or not 1<=len(ks)<=8:raise ValueError('bounded composition')
            for k in ks:_key(k)
            counts=Counter(ks)
            if any(k not in table for k in counts):out.append(None);continue
            mean=np.zeros(self.width);groups=[];pins=set();trace=0.
            for k,c in counts.items():
                r,d,p,number,diag,tr=table[k];mean+=c*r;w=c*c/number;trace+=w*tr;groups.append((k,d,w,diag));pins.update(p)
            norm2=float(mean@mean);bias2=norm2-trace;tr_cov2=0.;mahal=0.
            for i,(k,d,w,diag) in enumerate(groups):
                tr_cov2+=w*w*diag;mahal+=w*float(np.mean((d@mean)**2))
                for j,f,v,_ in groups[:i]:
                    # cache ordered (not unordered) to preserve floating sum
                    # ordering of the original product even under transposition.
                    pair=(k,j)
                    if pair not in cache:cache[pair]=float(np.mean((d@f.T)**2))
                    tr_cov2+=2*w*v*cache[pair]
            vi=2*trace*trace/self.width+4*trace*max(bias2,0.)/self.width;vp=2*max(tr_cov2,0.)+4*max(mahal,0.)
            out.append(dict(point=np.sqrt(max(bias2,0.)),iso=np.sqrt(max(bias2+2.5*np.sqrt(max(vi,0.)),0.)),pair=np.sqrt(max(bias2+2.5*np.sqrt(max(vp,vi,0.)),0.)),raw=np.sqrt(norm2),source_pins=tuple(sorted(pins))))
        return tuple(out)


def prepare(owner,ledger,*,expected_owner,expected_ledger):
    if type(ledger)is not RiskLedger or not ledger._verify(owner,expected_owner,expected_ledger):raise ValueError('trusted current risk ledger')
    records=[]
    for r in ledger.records:
        a=owner.predict((r.key,),expected_digest=expected_owner)
        if a.vector is None or a.source_pins!=r.proof:continue
        records.append((r.key,r.mean,r.diffs,r.source_pins,r.count))
    plan=PreparedRisk(expected_owner,expected_ledger,owner.width,tuple(records));object.__setattr__(plan,'_seal',plan.digest());return plan
