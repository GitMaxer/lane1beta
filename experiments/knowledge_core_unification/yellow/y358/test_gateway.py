import unittest
import numpy as np
from experiments.knowledge_core_unification.hkb.superposition import Memory as HKB
from ..y286.bridge import qualified
from ..y338.gateway import CurrentM
from ..y350.relation import world,key
from .gateway import Composition
class Tests(unittest.TestCase):
    def test_geometry_never_identifies_factual_composition(self):
        body,_,_,names,_,_=world(23811);mem=HKB.acquire(body,('sense',),width=256,seed=23811)
        base=CurrentM(mem,'actual-owner');s=names[0];a=key(s,'A');d=key(s,'D')
        ap,aps=qualified(mem,a);dp,dps=qualified(mem,d);x=np.eye(256)[:2]
        for i,v in enumerate(x):base.admit(a,ap,aps,i,'A'+str(i),v,expected_root=base.root)
        g=Composition(mem,base);root=g.root;z=x.copy()
        for bad in (x[::-1],np.eye(256)[2:4]):
            with self.assertRaises(ValueError):g.admit(s,'D',ap,dp,aps,dps,'D',bad,z,expected_root=root)
            self.assertEqual(root,g.root)
        g.admit(s,'D',ap,dp,aps,dps,'D',x,z,expected_root=root)
        self.assertIsNone(g._pairs[0].ya);self.assertIsNone(g._pairs[0].yb)
        self.assertNotIn('D',g._transforms)
        with self.assertRaises(ValueError):g.issue('D')
        root=g.root
        with self.assertRaises(ValueError):g.admit(s,'D',ap,dp,aps,dps,'D2',x,z,expected_root=root)
        self.assertEqual(g.root,root)
        body.revoke(dps[0]);mem=mem.refresh()
        result=g.refresh(mem)
        self.assertEqual(result['revoked']['D'],1)
        self.assertEqual(len(base._events),2)
        with self.assertRaises(ValueError):g.issue('D')
if __name__=='__main__':unittest.main()
