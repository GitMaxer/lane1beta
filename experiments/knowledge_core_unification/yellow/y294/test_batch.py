import unittest
import numpy as np
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory
from ..y286.bridge import qualified
from ..y291.qualified_archive import Archive
from .batch import BatchArchive,qualified_many
class Tests(unittest.TestCase):
    def test_exact_and_rollback(self):
        w=world(83491,8);m=Memory.acquire(w.body,('sense',),width=256,seed=1);a=Archive(m,'o','e');b=BatchArchive(m,'o','e')
        keys=[(*HOME,'sense','agent',s,'patient') for s in w.states];batch,pages=qualified_many(m,keys)
        ops=[]
        for k in keys:
            p,pins=qualified(m,k);self.assertEqual((p,pins),batch[k])
            raw=np.full((2,128),2,dtype='<f4');gated=np.zeros((2,256),dtype='<f4');z=np.zeros(2,dtype='u1')
            rec=(dict(owner='o',encoder='e',source=k[5],pins=pins),raw,gated,z,'pin')
            ops.append((k,0,p,pins,[rec]))
        r=b.root;plan=b.issue()
        invalid=list(ops);last=invalid[-1];invalid[-1]=(*last[:4],[last[4][0],last[4][0]])
        with self.assertRaises(ValueError):b.admit_many(invalid,expected_root=r)
        self.assertEqual(b.root,r);self.assertEqual(b.read([],plan),())
        rr=b.admit_many(ops,expected_root=r)
        ids={}
        for op in ops:ids[op[0]]=a.admit(*op,expected_root=a.root)
        self.assertEqual(ids,rr['records']);self.assertEqual(a.root,b.root)
        with self.assertRaises(ValueError):b.read([],plan)
        p=b.issue();requests=[(k,ids[k][0],0) for k in keys]
        for x,y in zip(a.read(requests,a.issue()),b.read(requests,p),strict=True):np.testing.assert_array_equal(x.raw,y.raw)
        with self.assertRaises(ValueError):b.admit_many([ops[0],ops[0]],expected_root=b.root)
        self.assertEqual(b.read([],p),())
