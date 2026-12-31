import unittest
import numpy as np
from .local_chart_revision import LocalChartOwner
from .revision_intervention import Pair
from .intervention_geometry import Observation
from .refine_local_chart import refine

class RefineTest(unittest.TestCase):
    def test_atomic_precision_and_protected(self):
        a=np.zeros(256);a[0]=1;b=np.zeros(256);b[1]=1;old=a.copy();old[2]=.07;old/=np.linalg.norm(old);count=0
        def group(v,key=None):
            nonlocal count
            rows=[]
            for i in range(8):
                count+=1;g=f's{count}';before=tuple([0.]*256);after=tuple(map(float,v));rows.append(Pair(g,before,after) if key is None else Observation(g,key,before,after))
            return rows
        o=LocalChartOwner(256);o=o.acquire(group(old),group(old),expected_digest=o.digest());o=o.acquire(group(b),group(b),expected_digest=o.digest());o=o.bind((7,),group(a,(7,)),group(a,(7,)),expected_digest=o.digest());o=o.bind((8,),group(b,(8,)),group(b,(8,)),expected_digest=o.digest());target=next(x.axis for x in o.active_aliases() if x.key==(7,));prev=o.predict(((8,),),expected_digest=o.digest());p=o.digest()
        bad,reason=refine(o,target,group(a),group(a),(((7,),group(b,(7,)),group(b,(7,))),),expected_digest=p);self.assertEqual(bad,o);self.assertEqual(reason,'dependent_requalification_failed')
        n,reason=refine(o,target,group(a),group(a),(((7,),group(a,(7,)),group(a,(7,))),),expected_digest=p);self.assertEqual(reason,'refined');np.testing.assert_allclose(n.predict(((7,),),expected_digest=n.digest()).vector,a,atol=1e-10);self.assertEqual(n.predict(((8,),),expected_digest=n.digest()),prev)
        with self.assertRaises(ValueError):refine(o,target,group(a),group(a),(),expected_digest=p)
