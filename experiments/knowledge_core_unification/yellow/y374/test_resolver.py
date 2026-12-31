import unittest
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory as HKB
from ..y373.resolver import Resolver as Joint
from .resolver import Resolver
class Tests(unittest.TestCase):
    def test_factorized_boundary_and_ambiguity(self):
        w=world(37491,2);m=HKB.acquire(w.body,('sense',),width=256,seed=11);a,b=[(*HOME,'sense','agent',s,'patient') for s in w.states]
        tr={a:[[100,10,11,101],[200,10,11,201]],b:[[100,12,13,101],[200,12,13,201]]}
        j=Joint(m,tr);r=Resolver(m,tr)
        self.assertIsNone(j.route([200,10,11,101]));self.assertEqual(r.route([200,10,11,101])[0],a)
        self.assertIsNone(r.route([300,10,11,101]));self.assertIsNone(r.route([200,10,11,999,101]))
        self.assertIsNone(r.route([100,10,11,101,200,12,13,201]))
if __name__=='__main__':unittest.main()
