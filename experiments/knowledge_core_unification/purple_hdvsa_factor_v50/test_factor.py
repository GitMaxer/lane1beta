import dataclasses,unittest
import numpy as np
from factor import *
class TestFactor(unittest.TestCase):
    def setUp(self):
        self.vals={r:code([j]) for j,r in enumerate(ROLES)}
        self.rec=Record('owner',self.vals)
        self.new=code([42]);self.r='ACTION'
    def test_exact_inverse(self):
        x=np.arange(2048,dtype=np.int16).reshape(8,256)
        for r in ROLES:np.testing.assert_array_equal(unbind(bind(x,r),r),x)
    def test_all_roles_and_reversible(self):
        for r in ROLES:
            pre=self.rec.aggregate
            self.rec.edit(receipt(self.rec,r,self.new),self.new)
            edited=dict(self.vals);edited[r]=self.new
            np.testing.assert_array_equal(self.rec.aggregate,bundle(edited))
            self.assertLessEqual(np.count_nonzero(pre!=self.rec.aggregate),80)
            for k in ROLES:
                if k!=r:np.testing.assert_array_equal(self.rec.read_slot(k),self.vals[k])
            self.rec.edit(receipt(self.rec,r,self.vals[r]),self.vals[r])
            np.testing.assert_array_equal(self.rec.aggregate,pre)
    def test_wrong_owner_role_epoch_and_hash_rollback(self):
        t=receipt(self.rec,self.r,self.new);pre=self.rec.aggregate
        for changes in [{'owner':'foreign'},{'epoch':1},{'role':'NOT_ROLE'},{'role':'AGENT'},{'bundle_sha':'fake'},{'old_sha':'fake'},{'new_sha':'fake'}]:
            with self.assertRaises(ValueError):self.rec.edit(dataclasses.replace(t,**changes),self.new)
            np.testing.assert_array_equal(self.rec.aggregate,pre)
            self.assertEqual(self.rec.epoch,0)
        self.rec.edit(t,self.new);after=self.rec.aggregate
        with self.assertRaises(ValueError):self.rec.edit(t,self.new)
        np.testing.assert_array_equal(self.rec.aggregate,after)
        self.assertEqual(self.rec.epoch,1)
    def test_reject_invalid_new_and_no_alias(self):
        t=receipt(self.rec,self.r,self.new);pre=self.rec.aggregate
        with self.assertRaises(ValueError):self.rec.edit(t,np.ones((8,256),dtype=np.int8))
        a=self.rec.aggregate;a.fill(0);np.testing.assert_array_equal(self.rec.aggregate,pre)
        a=self.rec.read_slot(self.r);a.fill(0)
        np.testing.assert_array_equal(self.rec.read_slot(self.r),self.vals[self.r])
        self.rec.edit(t,self.new);self.new.fill(0)
        np.testing.assert_array_equal(self.rec.read_slot(self.r),code([42]))
    def test_multiedit_stress(self):
        rng=np.random.default_rng(20261230);state=dict(self.vals)
        for j in range(400):
            r=ROLES[int(rng.integers(4))];v=code([int(rng.integers(10000))])
            self.rec.edit(receipt(self.rec,r,v),v);state[r]=v
            np.testing.assert_array_equal(self.rec.aggregate,bundle(state))
    def test_tie_refuses(self):
        v=np.zeros((8,256),dtype=np.int8)
        self.assertIsNone(cleanup(v,'AGENT',[self.vals['AGENT'],self.vals['ACTION']]))
if __name__=='__main__':unittest.main()
