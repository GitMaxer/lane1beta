import unittest
import itertools
import numpy as np
from .participant_pair_risk import threshold

class TestParticipantRisk(unittest.TestCase):
    def test_exact_rank_and_small_sample(self):
        for v in ([1.,2.,3.,4.,5.],[1.,1.,2.,2.,3.],[1.,2.,float('inf'),float('inf'),float('inf')]):
            for alpha in (.1,.2,.4,.6,.8):
                failures=0;bounds=[]
                for i,x in enumerate(v):
                    th,b,_=threshold(v[:i]+v[i+1:],alpha);failures+=int(x<=th);bounds.append(b)
                self.assertLessEqual(failures/len(v),min(bounds))
        self.assertEqual(threshold([1,2],.1),(-float('inf'),0.,0))
        with self.assertRaises(ValueError):threshold([1,float('nan')],.1)
