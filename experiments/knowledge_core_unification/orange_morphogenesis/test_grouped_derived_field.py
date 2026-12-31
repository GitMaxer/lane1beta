import unittest,numpy as np
from .test_derived_experience_field import fixture
from .grouped_derived_field import GroupedDerivedField
from .derived_field_refresh import refresh_fields
from ..hkb.contract import LABELS
from ..hkb.relation_example import event

class GroupedDerivedTest(unittest.TestCase):
    def test_group_partition_and_duplicate_observation(self):
        c,r,packet=fixture();qual=dict(expected_generation=c.digest(),scope='motion',context='window',predicate='motion');m=GroupedDerivedField(c,r,**qual);q=np.array([np.arange(47)/50,np.zeros(47)]);z=m.predict(c,q,expected_generation=c.digest());b=GroupedDerivedField(c,r[::-1],**qual);np.testing.assert_array_equal(z,b.predict(c,q,expected_generation=c.digest()));self.assertEqual(m.model_pin,b.model_pin)
        z={k:[.1,.8,.1] for k in LABELS[:47]};lev={k:0 for k in z}
        p=event('x8','g0','x8','motion','sensor',partition='fit',scope='motion',context='window',before=z,after=z,before_levels=lev,after_levels=lev);rr=c.revise((p,),expected_digest=c.digest())[0].receipt;qual['expected_generation']=c.digest();new=GroupedDerivedField(c,r+(rr,),**qual);self.assertEqual(new.fit_groups,m.fit_groups);self.assertEqual(new.fit_rows,m.fit_rows+1);control=GroupedDerivedField(c,r+(rr,),group_balance=False,**qual);self.assertEqual(control.fit_groups,new.fit_groups);self.assertNotEqual(control.model_pin,new.model_pin);self.assertTrue(np.isfinite(control.predict(c,q,expected_generation=c.digest())).all());adaptive=GroupedDerivedField(c,r+(rr,),adaptive_weight=True,**qual);self.assertLessEqual(adaptive.cal_loss,min(new.cal_loss,control.cal_loss)+1e-14);self.assertIn(adaptive.weight_power,(0.,.25,.5,.75,1.));(fresh,)=refresh_fields(c,(new,),expected_generation=c.digest());self.assertIs(fresh._W,new._W);np.testing.assert_array_equal(fresh.predict(c,q,expected_generation=c.digest()),new.predict(c,q,expected_generation=c.digest()))
        with self.assertRaises(ValueError):m.predict(c,q,expected_generation=c.digest())
        with self.assertRaises(ValueError):GroupedDerivedField(c,r+(rr,rr),**qual)
        p=event('x9','g0','x9','motion','sensor',partition='validate',scope='motion',context='window',before=z,after=z,before_levels=lev,after_levels=lev);rr2=c.revise((p,),expected_digest=c.digest())[0].receipt;qual['expected_generation']=c.digest()
        with self.assertRaises(ValueError):GroupedDerivedField(c,r+(rr,rr2),**qual)
