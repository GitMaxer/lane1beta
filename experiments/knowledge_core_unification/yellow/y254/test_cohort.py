import unittest
from dataclasses import replace
import numpy as np
from experiments.knowledge_core_unification.hkb.body import KnowledgeBody
from experiments.knowledge_core_unification.hkb.bound_world import HOME,FACETS,paired
from experiments.knowledge_core_unification.hkb.contract import LABELS
from experiments.knowledge_core_unification.hkb.superposition import Memory
from .cohort import Coupling

AXES=FACETS[:2]
def law(strength,shift):
    return (1-strength)*np.ones((3,3))/9+strength*np.roll(np.eye(3),shift,axis=1)/3
def draw(rng,n,p):
    return np.array([divmod(i,3) for i in rng.choice(9,n,p=p.ravel())])
def state(pair):
    return {k:tuple(np.eye(3)[p]) for k,p in zip(AXES,pair,strict=True)}
def fixture(seed,width,n,strength=.9,shift=0):
    rng=np.random.default_rng(seed);names=tuple(f'{part}-{i}' for part,count in (('fit',n),('cal',64)) for i in range(count))
    body=KnowledgeBody('yellow-cohort',(*names,'sensor'),{'sense':('agent','patient')})
    sample=draw(rng,n+64,law(strength,shift));keys=[];pins=[]
    for i,(who,row) in enumerate(zip(names,sample,strict=True)):
        part='fit' if i<n else 'validate';keys.append((*HOME,'sense','agent',who,'patient'))
        for g in ('red','blue'):
            pins.append(body.write(paired('obs-'+who,g+'-'+who,part,who,'sense','sensor',{},state(row))).receipt)
    memory=Memory.acquire(body,('sense',),width=width,seed=seed)
    return rng,body,memory,tuple(keys[:n]),tuple(keys[n:]),sample,pins

class CohortTests(unittest.TestCase):
    def test_exact_counts_and_source_revision(self):
        for width in (256,512):
            rng,b,m,fit,cal,sample,pins=fixture(21301,width,64)
            plan=Coupling.compile(m,fit,cal,*map(LABELS.__getitem__,AXES));self.assertIsNotNone(plan)
            exp=np.zeros((3,3),int)
            for x,y in sample[:64]:exp[x,y]+=1
            np.testing.assert_array_equal(plan.counts,exp);self.assertTrue(plan.qualified)
            self.assertIsNone(replace(plan,joint=((1.,0.,0.),)*3).inferred_distribution())
            who=fit[0][5];x,y=sample[0];new=(int(x),int((y+1)%3))
            for g in ('red','blue'):
                b.write(paired('obs-'+who,g+'-'+who,'fit',who,'sense','sensor',{},state(new),revision=1),expected_prior=0)
            self.assertIsNone(plan.inferred_distribution())
            newm=m.refresh();newp=Coupling.compile(newm,fit,cal,*map(LABELS.__getitem__,AXES))
            exp[x,y]-=1;exp[new]+=1
            np.testing.assert_array_equal(newp.counts,exp)
    def test_partition_and_overlap(self):
        _,b,m,fit,cal,_,_=fixture(21307,256,32)
        with self.assertRaises(ValueError):Coupling.compile(m,fit,fit,*map(LABELS.__getitem__,AXES))
        self.assertIsNone(Coupling.compile(m,cal,fit,*map(LABELS.__getitem__,AXES)))
        # A partial revocation excludes the whole entity, not just reducing its weight.
        s=b.read(__import__('experiments.knowledge_core_unification.hkb.superposition',fromlist=['_probe'])._probe(fit[0]).wire())
        b.revoke(s.pins[0]);self.assertIsNone(Coupling.compile(m.refresh(),fit,cal,*map(LABELS.__getitem__,AXES)))
    def test_separately_attested_marginals_are_not_joint(self):
        _,b,m,fit,cal,sample,pins=fixture(21309,256,32)
        who=fit[0][5]
        for pin in pins[:2]:assert b.revoke(pin).operation=='revoke'
        for axis,value in zip(AXES,sample[0],strict=True):
            for g in ('red','blue'):
                b.write(paired('obs-'+who,g+'-partial-'+str(axis)+'-'+who,'fit',who,'sense','sensor',{}, {axis:tuple(np.eye(3)[value])}))
        current=m.refresh();status,field=current.recover(fit[0]);self.assertEqual(status,'recovered')
        self.assertEqual(len(field.rows),2)
        self.assertIsNone(Coupling.compile(current,fit,cal,*map(LABELS.__getitem__,AXES)))
if __name__=='__main__':unittest.main()
