import unittest
import numpy as np
from dataclasses import replace
from .conditional_chart import ConditionalOwner
from .revision_intervention import Pair
from .intervention_geometry import Observation
class ConditionalTest(unittest.TestCase):
    def test_conditional_source_and_stale(self):
        def rows(prefix,key=None,sign=1):
            out=[]
            for i in range(8):
                b=np.zeros(256);b[0]=i/8.;a=b.copy();a[1]=sign*(.5+b[0]);v=tuple(map(float,b));w=tuple(map(float,a));g=f'{prefix}:{i}';out.append(Pair(g,v,w) if key is None else Observation(g,key,v,w))
            return out
        o=ConditionalOwner(256);o=o.acquire(rows('f'),rows('c'),expected_digest=o.digest());o=o.bind((7,),rows('lf',(7,)),rows('lc',(7,)),expected_digest=o.digest());p=o.digest();x=tuple([.25]+[0.]*255);r=o.predict((7,),x,expected_digest=p);self.assertIsNotNone(r.vector);self.assertAlmostEqual(r.vector[1],.75,delta=.03)
        rev=o.revoke('f:0',expected_digest=p);self.assertIsNone(rev.predict((7,),x,expected_digest=rev.digest()).vector);self.assertEqual(o.predict((7,),x,expected_digest=rev.digest()).status,'foreign_generation');self.assertFalse(replace(o,charts=()).current())
        self.assertEqual(o.predict((7,),tuple([100.]+[0.]*255),expected_digest=p).status,'uncertain')
