"""Independent target-regime source calibration of the Y255 association hypothesis.
Not a factual reader, not evidence that declared samples are iid.
"""
from dataclasses import dataclass,field
from hashlib import sha256
import numpy as np
from experiments.knowledge_core_unification.hkb.contract import INDEX,encode
from experiments.knowledge_core_unification.hkb.superposition import _probe,values
from experiments.knowledge_core_unification.hkb.joint import factual
from ..y224.batch import recover_many
from ..y254.cohort import Coupling,_pole,_sign_tail
from ..y255.transport import propose,Transport

def _pins_unique(pins,groups,sources):
    g={pin[2] for pin in pins};s={pin[0] for pin in pins}
    if len(g)!=len(pins) or len(s)!=len(pins) or g&groups or s&sources:return False
    groups.update(g);sources.update(s);return True

@dataclass(frozen=True)
class Calibrated:
    base:Coupling
    regimes:tuple
    witnesses:tuple
    means:tuple
    n:int
    mean:float
    sign_p:float
    qualified:bool
    _seal:str=field(default='',init=False,repr=False)

    def fingerprint(self):
        return sha256(encode(['yellow.target-regime.v1',self.base._seal,self.base.memory.generation,
                              self.regimes,self.witnesses,self.means,self.n,self.mean,self.sign_p,self.qualified])).hexdigest()

    def current(self):
        try:return bool(self._seal) and self._seal==self.fingerprint() and self.base.current()
        except (ValueError,TypeError,AttributeError,OverflowError):return False

    @classmethod
    def compile(cls,base,regimes):
        if type(base) is not Coupling or type(regimes) is not tuple or not 2<=len(regimes)<=8:
            raise ValueError('bounded two-to-eight target calibration regimes')
        if base.inferred_distribution() is None:return None
        keys=[]
        for r in regimes:
            if type(r) is not tuple or len(r)!=2 or type(r[0]) is not tuple or len(r[0])!=7 or type(r[1]) is not tuple or not 24<=len(r[1])<=256:
                raise ValueError('typed marginal and co-observation calibration cohort')
            if any(type(k) is not tuple or len(k)!=7 for k in r[1]):raise ValueError('typed co-observation key')
            keys.extend((r[0],*r[1]))
        if len(set(keys))!=len(keys) or set(keys)&{k for k,_ in base.witnesses}:raise ValueError('source-disjoint entities')
        m=base.memory;body=m.owner;facets=tuple(map(INDEX.__getitem__,base.facets))
        if any(k[:5]+(k[6],)!=base.context for k in keys):raise ValueError('same directed scope')
        groups={pin[2] for _,pins in base.witnesses for pin in pins};sources={pin[0] for _,pins in base.witnesses for pin in pins}
        witnesses=[];diagnostics=[];means=[];gains=[]
        slots={s.key:s for page in m.pages for s in page.slots}
        for soft,categorical in regimes:
            pred=propose(base,soft,assume_invariant_association=True)
            if pred.distribution is None or not _pins_unique(pred.source_pins,groups,sources):return None
            if any(body._active[pin[0]][1].partition!='validate' for pin in pred.source_pins):return None
            witnesses.append((soft,pred.source_pins));P=np.array(pred.distribution)
            pm=P.sum(1);qm=P.sum(0);ind=np.outer(pm,qm);rg=[]
            batch=recover_many(m,categorical)
            for key,(status,field) in zip(categorical,batch.rows,strict=True):
                if status!='recovered':return None
                f=factual(body,_probe(key))
                if f.evidence.status!='observed' or key not in slots or slots[key].proof!=sha256(encode(f.evidence.pins)).hexdigest():return None
                if tuple((a,b) for a,b,_ in field.rows)!=tuple((a,b) for a,b,_ in f.paired.rows) or not np.allclose(values(field),values(f.paired),atol=1e-8,rtol=0.):return None
                d={i:p for i,_,p in field.rows}
                if any(k not in d for k in facets):return None
                try:pair=tuple(_pole(d[k]) for k in facets)
                except ValueError:return None
                reverse=key[4]==body.roles[key[3]][1]
                for pin in f.evidence.pins:
                    _,row=body._active[pin[0]];coords=dict(row.before if reverse else row.after)
                    if not row.present or row.partition!='validate' or any(k not in coords for k in facets):return None
                    try:
                        if tuple(_pole(coords[k]) for k in facets)!=pair:return None
                    except ValueError:return None
                pins=f.evidence.pins
                if len({pin[2] for pin in pins})<body._minimum or not _pins_unique(pins,groups,sources):return None
                witnesses.append((key,pins))
                # Observation incompatible with declared zero marginal is not a valid regime.
                if P[pair]<=0 or ind[pair]<=0:return None
                rg.append(float(np.log(P[pair]/ind[pair])))
            gains.extend(rg);means.append(float(np.mean(rg)));diagnostics.append((soft,tuple(map(float,pm)),tuple(map(float,qm))))
        g=np.array(gains);wins=int(np.count_nonzero(g>1e-12));loss=int(np.count_nonzero(g< -1e-12))
        sign=_sign_tail(wins,wins+loss);mean=float(g.mean())
        ok=bool(mean>=.02 and min(means)>=0. and sign<=.05)
        result=cls(base,tuple(diagnostics),tuple(witnesses),tuple(means),len(gains),mean,sign,ok)
        object.__setattr__(result,'_seal',result.fingerprint())
        return result if result.current() else None

    def predict(self,key):
        def deny(s):return Transport(s,self.base.memory.generation,(),None,0)
        if not self.current() or not self.qualified:return deny('unqualified_or_stale_target_regime')
        if any(k==key for k,_ in self.witnesses):return deny('target_calibration_entity')
        r=propose(self.base,key,assume_invariant_association=True)
        if r.distribution is None:return r
        groups={pin[2] for _,pins in self.witnesses for pin in pins};sources={pin[0] for _,pins in self.witnesses for pin in pins}
        if not _pins_unique(r.source_pins,groups,sources):return deny('target_calibration_source_overlap')
        P=np.array(r.distribution);p=P.sum(1);q=P.sum(0)
        dist=min((float(np.abs(p-a).sum())+float(np.abs(q-b).sum()))/2 for _,a,b in self.regimes)
        if dist>.30+1e-12:return deny('outside_calibrated_marginal_support')
        if not self.current():return deny('stale')
        return Transport('calibrated_population_hypothesis',r.generation,r.source_pins,r.distribution,r.iterations)
