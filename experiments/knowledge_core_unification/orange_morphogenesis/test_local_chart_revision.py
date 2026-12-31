import unittest
import numpy as np
from .local_chart_revision import LocalChartOwner
from .revision_intervention import Pair
from .intervention_geometry import Observation

class ChartTest(unittest.TestCase):
    def test_close_local_source_and_duplicate(self):
        a=np.zeros(256);a[0]=1;b=a*.97;b[1]=np.sqrt(1-.97**2);count=0
        def group(v,key=None):
            nonlocal count
            rows=[]
            for i in range(8):
                count+=1;g=f's{count}';before=tuple([0.]*256);after=tuple(map(float,v));rows.append(Pair(g,before,after) if key is None else Observation(g,key,before,after))
            return rows
        o=LocalChartOwner(256);f=group(a);o=o.acquire(f,group(a),expected_digest=o.digest());o=o.bind((7,),group(a,(7,)),group(a,(7,)),expected_digest=o.digest());before=o.predict(((7,),),expected_digest=o.digest())
        d=o.acquire(group(a),group(a),expected_digest=o.digest());self.assertEqual(len(d.active_axes()),1);self.assertEqual(d.predict(((7,),),expected_digest=d.digest()),before)
        n=d.acquire(group(b),group(b),expected_digest=d.digest());n=n.bind((8,),group(b,(8,)),group(b,(8,)),expected_digest=n.digest());self.assertEqual(len(n.active_axes()),2)
        v=n.predict(((8,),),expected_digest=n.digest());np.testing.assert_allclose(v.vector,b,atol=1e-14);self.assertEqual(n.predict(((7,),),expected_digest=n.digest()),before)
        r=n.revoke(f[0].group,expected_digest=n.digest());self.assertIsNone(r.predict(((7,),),expected_digest=r.digest()).vector);self.assertEqual(r.predict(((8,),),expected_digest=r.digest()),v)
