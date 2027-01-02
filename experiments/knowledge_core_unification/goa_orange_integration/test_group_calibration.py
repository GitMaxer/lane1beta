import unittest
import numpy as np
from .group_calibration import calibrate_group_max,candidate_set,singleton_roles

class TestCalibration(unittest.TestCase):
    def test_group_not_row(self):
        t=calibrate_group_max([1,2,3,4],['a','a','a','b'],.5)
        self.assertEqual((t.groups,t.rank,t.value),(2,2,4.))
        duplicate=calibrate_group_max([1,2,3,4]*100,['a','a','a','b']*100,.5)
        self.assertEqual(t,duplicate)

    def test_insufficient_groups_is_full_set(self):
        t=calibrate_group_max(range(7),list(range(7)),.1)
        self.assertFalse(t.informative)
        mask=candidate_set([[1,2],[4,5]],t)
        self.assertTrue(mask.all())
        _,unique=singleton_roles(mask,[0,1]);self.assertFalse(unique)

    def test_full_rank_exchangeability(self):
        scores=np.arange(1.,9.)
        covered=[]
        for held in range(8):
            cal=np.delete(scores,held)
            t=calibrate_group_max(cal,list(range(7)),.25)
            covered.append(scores[held]<=t.value)
        self.assertEqual(sum(covered),6)

    def test_singleton_and_ambiguity(self):
        masks=np.array([[[True,False],[False,True]],[[True,True],[False,True]],[[False,False],[False,True]]])
        identities,valid=singleton_roles(masks,[4,5])
        np.testing.assert_array_equal(valid,[True,False,False]);np.testing.assert_array_equal(identities[0],[4,5])

    def test_bad_values(self):
        with self.assertRaises(ValueError): calibrate_group_max([1,np.nan],['a','b'],.25)
        with self.assertRaises(ValueError): calibrate_group_max([1],['a'],1)
        with self.assertRaises(ValueError): singleton_roles([[True,False]],[1,1])

if __name__=='__main__': unittest.main()
