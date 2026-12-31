import unittest
import numpy as np
from .lowrank_intervention import fit
from .intervention_geometry import Observation

class LowRankTest(unittest.TestCase):
    def test_rank_and_mixture(self):
        z=np.zeros(256);a=z.copy();b=z.copy();a[0]=1;b[1]=1
        def make(prefix,idx,values):return [Observation(f'{prefix}:{idx}:{j}',(idx,),tuple(map(float,z)),tuple(map(float,v))) for j,v in enumerate(values)]
        fr=make('f',1,[a]*4)+make('f',2,[b]*4)+make('f',3,[a,b,a,b]);cr=make('c',1,[a]*4)+make('c',2,[b]*4)+make('c',3,[b,a,b,a]);m=fit(fr,cr)
        self.assertEqual(len(m.basis),2);self.assertEqual(len(m.aliases),2)
        p=m.digest();np.testing.assert_allclose(m.predict(((1,),(2,)),expected_digest=p).vector,a+b,atol=1e-14)
        self.assertEqual(m.predict(((3,),),expected_digest=p).status,'unknown')
        self.assertEqual(m.predict(((1,),),expected_digest='bad').status,'foreign_generation')
        with self.assertRaises(ValueError):fit(fr,cr+[fr[0]])
