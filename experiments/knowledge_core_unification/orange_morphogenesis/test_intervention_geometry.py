import unittest
import numpy as np
from .intervention_geometry import Observation,fit

class InterventionTests(unittest.TestCase):
    def build(self):
        z=np.zeros(256);a=z.copy();a[0]=1;b=z.copy();b[1]=1
        def obs(g,k,v):return Observation(str(g),(k,),tuple(map(float,z)),tuple(map(float,v)))
        f=[obs(i,k,v) for i,(k,v) in enumerate([(7,a)]*3+[(8,-a)]*3+[(9,b)]*3+[(10,a),(10,b),(10,a)])]
        c=[obs(100+i,k,v) for i,(k,v) in enumerate([(7,a)]*2+[(8,-a)]*2+[(9,b)]*2+[(10,a)]*2)]
        return f,c,a,b
    def test_composed_and_refusal(self):
        f,c,a,b=self.build();m=fit(f,c);p=m.digest()
        self.assertEqual(len(m.axes),2);self.assertEqual(len(m.rows),3)
        np.testing.assert_array_equal(m.predict(((7,),(9,)),expected_digest=p).vector,a+b)
        np.testing.assert_array_equal(m.predict(((7,),(8,)),expected_digest=p).vector,np.zeros(256))
        self.assertEqual(m.predict(((10,),),expected_digest=p).status,'unknown')
        self.assertEqual(m.predict(((7,),),expected_digest='0'*64).status,'foreign_generation')
    def test_independence_and_correction(self):
        f,c,a,b=self.build()
        with self.assertRaises(ValueError):fit(f,c+[f[0]])
        m=fit(f,c);p=m.digest();c[0]=Observation(c[0].group,(7,),c[0].before,tuple(map(float,b)));n=fit(f,c)
        self.assertNotEqual(n.digest(),p);self.assertEqual(n.predict(((7,),),expected_digest=n.digest()).status,'unknown')
        np.testing.assert_array_equal(n.predict(((9,),),expected_digest=n.digest()).vector,b)
    def test_input_guards(self):
        f,c,a,b=self.build()
        with self.assertRaises(ValueError):Observation('x',(True,),tuple(a),tuple(b))
        with self.assertRaises(ValueError):Observation('x',(1,),tuple(a),tuple([float('nan')]*256))
        m=fit(f,c);p=m.digest();m.axes=tuple(reversed(m.axes));self.assertEqual(m.predict(((7,),),expected_digest=p).status,'foreign_generation')
