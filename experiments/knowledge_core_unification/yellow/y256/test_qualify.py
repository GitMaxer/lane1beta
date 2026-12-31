import unittest
from dataclasses import replace
import numpy as np
from experiments.knowledge_core_unification.hkb.body import KnowledgeBody
from experiments.knowledge_core_unification.hkb.bound_world import HOME,paired
from experiments.knowledge_core_unification.hkb.contract import LABELS
from experiments.knowledge_core_unification.hkb.superposition import Memory
from ..y254.cohort import Coupling
from ..y254.test_cohort import AXES,draw,law,state
from ..y255.transport import ipf
from .qualify import Calibrated

def fixture(seed,width,mode,n=64):
    rng=np.random.default_rng(seed)
    names=tuple(f'{part}-{i}' for part,count in (('fit',n),('cal',64)) for i in range(count))
    regime_names=tuple((f'soft-{j}',tuple(f'target-{j}-{i}' for i in range(48))) for j in range(2))
    held=tuple(f'held-{i}' for i in range(6))
    allnames=names+tuple(v for k,co in regime_names for v in (k,*co))+held
    body=KnowledgeBody('yellow-target',(*allnames,'sensor'),{'sense':('agent','patient')})
    prior=law(.85,0);base=draw(rng,n+64,prior)
    def write(who,part,field):
        for g in ('red','blue'):
            body.write(paired('obs-'+who,g+'-'+who,part,who,'sense','sensor',{},field))
        return (*HOME,'sense','agent',who,'patient')
    keys=tuple(write(who,'fit' if i<n else 'validate',state(row)) for i,(who,row) in enumerate(zip(names,base,strict=True)))
    anchor=((np.array([.5,.3,.2]),np.array([.4,.4,.2])),
            (np.array([.2,.3,.5]),np.array([.3,.3,.4])))
    regimes=[]
    for j,(soft,cat) in enumerate(regime_names):
        p,q=anchor[j];softkey=write(soft,'validate',dict(zip(AXES,(tuple(p),tuple(q)),strict=True)))
        changed=mode=='shifted' or (mode=='mixed' and j==1)
        true,_=ipf(law(.85,1 if changed else 0),p,q)
        categorical=tuple(write(k,'validate',state(v)) for k,v in zip(cat,draw(rng,len(cat),true),strict=True))
        regimes.append((softkey,categorical))
    held_keys=[];truths=[]
    for i,who in enumerate(held):
        if i==5:p=np.array([.99,.005,.005]);q=np.array([.005,.005,.99])
        else:
            p,q=(v.copy() for v in anchor[i%2]);p=np.roll(p,0)
        held_keys.append(write(who,'validate',dict(zip(AXES,(tuple(p),tuple(q)),strict=True))))
        true,_=ipf(prior,p,q);adverse,_=ipf(law(.85,1),p,q);truths.append((p,q,true,adverse))
    m=Memory.acquire(body,('sense',),width=width,seed=seed)
    c=Coupling.compile(m,keys[:n],keys[n:],*map(LABELS.__getitem__,AXES))
    return body,c,tuple(regimes),tuple(held_keys),tuple(truths)

class QualifyTests(unittest.TestCase):
    def test_stable_and_shift(self):
        for mode in ('stable','shifted','mixed'):
            b,base,regimes,held,truth=fixture(21351,256,mode)
            self.assertTrue(base.qualified)
            c=Calibrated.compile(base,regimes);self.assertIsNotNone(c)
            self.assertEqual(c.qualified,mode=='stable')
            if mode=='stable':
                self.assertEqual(c.predict(held[0]).status,'calibrated_population_hypothesis')
                self.assertEqual(c.predict(held[-1]).status,'outside_calibrated_marginal_support')
                self.assertEqual(c.predict(regimes[0][0]).status,'target_calibration_entity')
                self.assertEqual(replace(c,means=(1.,1.)).predict(held[0]).status,'unqualified_or_stale_target_regime')
                pin=c.predict(held[0]).source_pins[0];b.revoke(pin)
                self.assertEqual(c.predict(held[0]).status,'unqualified_or_stale_target_regime')
    def test_duplicate_regime_refused(self):
        _,base,regimes,_,_=fixture(21353,512,'stable')
        with self.assertRaises(ValueError):Calibrated.compile(base,(regimes[0],regimes[0]))
if __name__=='__main__':unittest.main()
