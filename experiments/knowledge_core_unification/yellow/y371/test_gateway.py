import unittest
import numpy as np
from experiments.knowledge_core_unification.hkb.superposition import Memory as HKB
from ..y286.bridge import qualified
from ..y350.relation import world,key
from ..y370.store import Store
from .gateway import FactorComposition
class Tests(unittest.TestCase):
    def test_geometry_only_no_factual_authority(self):
        body,_,_,names,_,_=world(23815);mem=HKB.acquire(body,('sense',),width=256,seed=23815);base=Store(mem,'owner')
        s=names[0];ka=key(s,'A');kd=key(s,'D');ap,aps=qualified(mem,ka);dp,dps=qualified(mem,kd);x=np.eye(256)[:2]
        for i,v in enumerate(x):base.admit(ka,ap,aps,i,'A'+str(i),v,expected_root=base.root)
        g=FactorComposition(mem,base);g.admit(s,'D',ap,dp,aps,dps,'D',x,x,expected_root=g.root)
        self.assertIsNone(g._pairs[0].ya);self.assertIsNone(g._pairs[0].yb)
        with self.assertRaises(ValueError):g.issue_many(('D',))
if __name__=='__main__':unittest.main()
