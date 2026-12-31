import unittest
import numpy as np
from experiments.knowledge_core_unification.hkb.superposition import Memory as HKB
from ..y286.bridge import qualified
from ..y338.gateway import CurrentM
from ..y350.relation import world,key
from .gateway import BatchComposition
class Tests(unittest.TestCase):
    def test_derived_span_seal(self):
        body,_,_,names,_,_=world(23813);mem=HKB.acquire(body,('sense',),width=256,seed=23813);base=CurrentM(mem,'owner')
        k=key(names[0],'A');p,pins=qualified(mem,k);x=np.eye(256)[0]
        base.admit(k,p,pins,1,'p1',x,expected_root=base.root);g=BatchComposition(mem,base)
        q=g._span();self.assertIs(q,g._span());self.assertEqual(g._span_builds,1)
        q.flags.writeable=True;q[0,0]+=1
        with self.assertRaises(ValueError):g._span()
        with self.assertRaises(ValueError):g.issue_many(('D','E'))
if __name__=='__main__':unittest.main()
