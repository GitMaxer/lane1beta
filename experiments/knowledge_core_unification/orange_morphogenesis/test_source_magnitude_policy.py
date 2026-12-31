import unittest,numpy as np
from .test_derived_experience_field import fixture,build
from .source_magnitude_policy import SourceMagnitudePolicy
from .grouped_derived_field import GroupedDerivedField
from ..global_merge.experience_core import ExperienceCore
class SourceMagnitudePolicyTest(unittest.TestCase):
    def test_source_only_gain_and_generation(self):
        c,r,packet=fixture();m=build(c,r);p=SourceMagnitudePolicy(c,m,expected_generation=c.digest());q=np.arange(47)/50;f=p.read(c,q,expected_generation=c.digest());d=m.predict(c,q,expected_generation=c.digest())-q
        np.testing.assert_allclose(f.direction*f.norm,d,atol=1e-15,rtol=0);self.assertLessEqual(f.gain,2);self.assertFalse(f.direction.flags.writeable);self.assertEqual(f.gain,0 if f.absent else 2*min(f.norm/p.bound,1));other=ExperienceCore.restore(c.snapshot())
        with self.assertRaises(ValueError):p.read(other,q,expected_generation=other.digest())
        with self.assertRaises(ValueError):SourceMagnitudePolicy(c,m,expected_generation=c.digest(),cap=3)
        grouped=GroupedDerivedField(c,r,expected_generation=c.digest(),scope='motion',context='window',predicate='motion',adaptive_weight=True);g=SourceMagnitudePolicy(c,grouped,expected_generation=c.digest());self.assertEqual(g.fit_groups,p.fit_groups)
        c.revise((packet(8),),expected_digest=c.digest())
        with self.assertRaises(ValueError):p.read(c,q,expected_generation=c.digest())
        with self.assertRaises(ValueError):SourceMagnitudePolicy(c,m,expected_generation=c.digest())
