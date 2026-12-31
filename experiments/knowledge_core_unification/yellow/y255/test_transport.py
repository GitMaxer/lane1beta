import unittest
import numpy as np
from experiments.knowledge_core_unification.hkb.body import KnowledgeBody
from experiments.knowledge_core_unification.hkb.bound_world import HOME,paired
from experiments.knowledge_core_unification.hkb.contract import LABELS
from experiments.knowledge_core_unification.hkb.superposition import Memory
from ..y254.cohort import Coupling
from ..y254.test_cohort import AXES,draw,law,state
from .transport import ipf,propose

def fixture(seed,width,n,strength=.85,shift=0,truths=None):
    rng=np.random.default_rng(seed);names=tuple(f'{part}-{i}' for part,count in (('fit',n),('cal',64)) for i in range(count))
    held=tuple(f'held-soft-{i}' for i in range(12))
    body=KnowledgeBody('yellow-association',(*names,*held,'sensor'),{'sense':('agent','patient')})
    sample=draw(rng,n+64,law(strength,shift));keys=[];held_keys=[];held_marginals=[]
    for i,(who,row) in enumerate(zip(names,sample,strict=True)):
        part='fit' if i<n else 'validate';keys.append((*HOME,'sense','agent',who,'patient'))
        for g in ('red','blue'):
            body.write(paired('obs-'+who,g+'-'+who,part,who,'sense','sensor',{},state(row)))
    for i,who in enumerate(held):
        if truths is None:
            p=rng.dirichlet(np.array([.4,.4,.4]));q=rng.dirichlet(np.array([.4,.4,.4]))
            if i%4==0:p=np.array([.8,.2,0.])
        else:p=truths[i].sum(1);q=truths[i].sum(0)
        held_keys.append((*HOME,'sense','agent',who,'patient'));held_marginals.append((p,q))
        for g in ('red','blue'):
            body.write(paired('obs-'+who,g+'-'+who,'validate',who,'sense','sensor',{},dict(zip(AXES,(tuple(p),tuple(q)),strict=True))))
    memory=Memory.acquire(body,('sense',),width=width,seed=seed)
    plan=Coupling.compile(memory,tuple(keys[:n]),tuple(keys[n:]),*map(LABELS.__getitem__,AXES))
    return rng,body,plan,tuple(held_keys),tuple(held_marginals)

class TransportTests(unittest.TestCase):
    def test_exact_marginals_and_odds(self):
        prior=law(.8,0);p=np.array([.1,.2,.7]);q=np.array([.2,.3,.5])
        x,k=ipf(prior,p,q);np.testing.assert_allclose(x.sum(1),p,atol=1e-12,rtol=0.);np.testing.assert_allclose(x.sum(0),q,atol=1e-12,rtol=0.)
        np.testing.assert_allclose(x[0,0]*x[1,1]/(x[0,1]*x[1,0]),prior[0,0]*prior[1,1]/(prior[0,1]*prior[1,0]),rtol=1e-10)
        x,k=ipf(prior,[.8,.2,0.],[0.,.5,.5]);self.assertEqual(float(x[2].sum()+x[:,0].sum()),0.)
    def test_actual_held_scope_and_stale(self):
        rng,b,c,keys,marg=fixture(21321,256,64);self.assertTrue(c.qualified)
        self.assertEqual(propose(c,keys[0]).status,'assumption_required')
        self.assertEqual(propose(c,c.witnesses[0][0],assume_invariant_association=True).status,'wrong_scope_or_training_source')
        p=propose(c,keys[0],assume_invariant_association=True);self.assertEqual(p.status,'inferred_association_hypothesis');self.assertFalse(p.execution_permitted)
        np.testing.assert_allclose(np.array(p.distribution).sum(1),marg[0][0],atol=1e-12,rtol=0.)
        b.revoke(p.source_pins[0]);self.assertEqual(propose(c,keys[0],assume_invariant_association=True).status,'unqualified_or_stale')
if __name__=='__main__':unittest.main()
