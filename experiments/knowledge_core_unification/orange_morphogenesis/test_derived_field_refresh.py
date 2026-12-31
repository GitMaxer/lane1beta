import unittest,numpy as np
from .test_derived_experience_field import fixture,build
from .derived_field_refresh import refresh_fields
from ..global_merge.experience_core import ExperienceCore
class DerivedFieldRefreshTest(unittest.TestCase):
    def test_batch_current_and_partial_refusal(self):
        c,r,packet=fixture();f=build(c,r);g=build(c,r[1:]);x=np.arange(47)/50;expected=[m.predict(c,x,expected_generation=c.digest()) for m in (f,g)]
        c.revise((packet(8),),expected_digest=c.digest());actual=refresh_fields(c,(f,g),expected_generation=c.digest())
        for a,b,z in zip(actual,(f,g),expected):
            self.assertIs(a._W,b._W);self.assertEqual(a.model_pin,b.model_pin);np.testing.assert_array_equal(a.predict(c,x,expected_generation=c.digest()),z)
            with self.assertRaises(ValueError):b.predict(c,x,expected_generation=c.digest())
        c.revise(revocations=(r[0],),expected_digest=c.digest());a,b=refresh_fields(c,actual,expected_generation=c.digest());self.assertIsNone(a);np.testing.assert_array_equal(b.predict(c,x,expected_generation=c.digest()),expected[1]);b.close()
        with self.assertRaises(ValueError):refresh_fields(c,(b,),expected_generation=c.digest())
        with self.assertRaises(ValueError):refresh_fields(c,(f,f),expected_generation=c.digest())
        other=ExperienceCore.restore(c.snapshot())
        with self.assertRaises(ValueError):refresh_fields(other,(f,),expected_generation=other.digest())
