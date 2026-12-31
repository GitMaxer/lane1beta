import unittest,numpy as np
from .test_derived_experience_field import fixture
from .grouped_derived_field import GroupedDerivedField
from ..hkb.contract import LABELS
from ..hkb.relation_example import event

class GroupedDerivedTest(unittest.TestCase):
    def test_group_partition_and_duplicate_observation(self):
        c,r,packet=fixture();qual=dict(expected_generation=c.digest(),scope='motion',context='window',predicate='motion');m=GroupedDerivedField(c,r,**qual);q=np.array([np.arange(47)/50,np.zeros(47)]);z=m.predict(c,q,expected_generation=c.digest());b=GroupedDerivedField(c,r[::-1],**qual);np.testing.assert_array_equal(z,b.predict(c,q,expected_generation=c.digest()));self.assertEqual(m.model_pin,b.model_pin)
        z={k:[.1,.8,.1] for k in LABELS[:47]};lev={k:0 for k in z}
        p=event('x8','g0','x8','motion','sensor',partition='fit',scope='motion',context='window',before=z,after=z,before_levels=lev,after_levels=lev);rr=c.revise((p,),expected_digest=c.digest())[0].receipt;qual['expected_generation']=c.digest();new=GroupedDerivedField(c,r+(rr,),**qual);self.assertEqual(new.fit_groups,m.fit_groups);self.assertEqual(new.fit_rows,m.fit_rows+1)
        with self.assertRaises(ValueError):m.predict(c,q,expected_generation=c.digest())
        with self.assertRaises(ValueError):GroupedDerivedField(c,r+(rr,rr),**qual)
        p=event('x9','g0','x9','motion','sensor',partition='validate',scope='motion',context='window',before=z,after=z,before_levels=lev,after_levels=lev);rr2=c.revise((p,),expected_digest=c.digest())[0].receipt;qual['expected_generation']=c.digest()
        with self.assertRaises(ValueError):GroupedDerivedField(c,r+(rr,rr2),**qual)
