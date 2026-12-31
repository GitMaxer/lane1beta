import unittest,numpy as np
from .test_derived_experience_field import fixture
from .hdc_grouped_temporal_field import HDCGroupedTemporalField
class HDCTemporalFieldTest(unittest.TestCase):
    def test_exact_current_and_modes(self):
        c,r,packet=fixture();qual=dict(expected_generation=c.digest(),scope='motion',context='window',predicate='motion',seed=42);q=np.array([np.arange(47)/50,np.zeros(47)])
        for kind in ('raw','hdc','hybrid'):
            a=HDCGroupedTemporalField(c,r,kind=kind,width=128,**qual);b=HDCGroupedTemporalField(c,r[::-1],kind=kind,width=128,**qual);np.testing.assert_array_equal(a.predict(c,q,expected_generation=c.digest()),b.predict(c,q,expected_generation=c.digest()));self.assertEqual(a.model_pin,b.model_pin);self.assertEqual(a.fit_groups,6);self.assertEqual(a.cal_groups,2);self.assertFalse(a._W.flags.writeable)
        c.revise((packet(8),),expected_digest=c.digest())
        with self.assertRaises(ValueError):a.predict(c,q,expected_generation=c.digest())
