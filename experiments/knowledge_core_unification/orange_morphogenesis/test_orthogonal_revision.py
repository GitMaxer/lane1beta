import unittest
from dataclasses import replace
import numpy as np
from .orthogonal_revision import OrthogonalOwner
from .revision_intervention import Pair
from .intervention_geometry import Observation

class OrthogonalTest(unittest.TestCase):
    def test_close_growth_and_exact_revision(self):
        a=np.zeros(256);a[0]=1;b=a*.97;b[1]=np.sqrt(1-.97**2);c=np.zeros(256);c[2]=1
        count=0
        def group(v,key=None):
            nonlocal count
            rows=[]
            for i in range(8):
                count+=1;g=f's{count}';before=tuple([0.]*256);after=tuple(map(float,v))
                rows.append(Pair(g,before,after) if key is None else Observation(g,key,before,after))
            return rows
        o=OrthogonalOwner(256);o=o.acquire(group(a),group(a),expected_digest=o.digest());o=o.bind((7,),group(a,(7,)),group(a,(7,)),expected_digest=o.digest());before=o.predict(((7,),),expected_digest=o.digest())
        self.assertEqual(len(o.active_atoms()),1);self.assertIsNotNone(before.vector)
        f=group(b);new=o.acquire(f,group(b),expected_digest=o.digest());new=new.bind((8,),group(b,(8,)),group(b,(8,)),expected_digest=new.digest())
        self.assertEqual(len(new.active_atoms()),2);self.assertEqual(new.predict(((7,),),expected_digest=new.digest()),before);np.testing.assert_allclose(new.predict(((8,),),expected_digest=new.digest()).vector,b,atol=1e-14)
        rev=new.revoke(f[0].group,expected_digest=new.digest());self.assertEqual(rev.predict(((7,),),expected_digest=rev.digest()),before);self.assertIsNone(rev.predict(((8,),),expected_digest=rev.digest()).vector)
        bad=replace(new,atoms=tuple(reversed(new.atoms)));self.assertFalse(bad.current());self.assertEqual(bad.predict(((7,),),expected_digest=bad.digest()).status,'foreign_generation')
        self.assertEqual(new.predict(((7,),),expected_digest=o.digest()).status,'foreign_generation')
