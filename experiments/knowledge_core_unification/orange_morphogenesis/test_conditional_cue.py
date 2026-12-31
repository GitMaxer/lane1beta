import unittest
import numpy as np
from .conditional_chart import ConditionalOwner
from .conditional_cue import fit
from .cue_intervention import CueObservation,fit as unconditional_fit
from .revision_intervention import Pair
from .intervention_geometry import Observation
class ConditionalCueTest(unittest.TestCase):
    def test_numeric_only_revoke(self):
        def rows(prefix,key=None):
            out=[]
            for i in range(8):
                b=np.zeros(256);b[0]=i/8.;a=b.copy();a[1]=.5+b[0];v=tuple(map(float,b));w=tuple(map(float,a));g=f'{prefix}:{i}';out.append(Pair(g,v,w) if key is None else Observation(g,key,v,w))
            return out
        o=ConditionalOwner(256);o=o.acquire(rows('f'),rows('c'),expected_digest=o.digest());o=o.bind((7,),rows('lf',(7,)),rows('lc',(7,)),expected_digest=o.digest());p=o.digest();x=tuple([1.]+[0.]*63);z=tuple([0.,1.]+[0.]*62);before=tuple([.25]+[0.]*255)
        fr=[CueObservation(f'f{i}',x,(7,)) for i in range(3)];cr=[CueObservation(f'c{i}',x,(7,)) for i in range(3)]+[CueObservation('neg',z,None)];r=fit(o,fr,cr,expected_owner=p);rp=r.digest();a=r.read(o,x,before,expected_owner=p,expected_digest=rp);self.assertAlmostEqual(a.vector[1],.75,delta=.03);self.assertIsNone(r.read(o,z,before,expected_owner=p,expected_digest=rp).vector)
        rev=o.revoke('f:0',expected_digest=p);re=r.refresh(o,rev,expected_old=p,expected_new=rev.digest(),expected_digest=rp);self.assertEqual(re.theta(),r.theta());self.assertIsNone(re.read(rev,x,before,expected_owner=rev.digest(),expected_digest=re.digest()).vector)
        with self.assertRaises(ValueError):unconditional_fit(o,fr,cr,expected_owner=p)
