import unittest,torch
from .benchmark_grouped_goal_field import GroupedReceiver
from .adaptive_microfield_budget import bounds,select,execute,prefix_only
import numpy as np
class TestBudget(unittest.TestCase):
    def test_zero_field_and_exact_all_groups(self):
        r=GroupedReceiver(256,94101);r.group(4);q=np.ones(64)/8;z=np.arange(256,dtype=float);x=torch.from_numpy(np.r_[q,np.zeros(256)].astype(np.float32))[None,:]
        self.assertTrue(np.all(bounds(r.trees[1],x)==0));self.assertFalse(select(bounds(r.trees[1],x),0.).any())
        a=r.episode(q,z,ticks=8,field_scale=10.);b=execute(r,q,z,np.ones(4,bool),ticks=8,field_scale=10.)
        np.testing.assert_array_equal(a['spikes'],b['spikes']);np.testing.assert_array_equal(a['mesh'],b['mesh'])
        self.assertEqual(prefix_only(r.trees[1].groups[0]).d,64)
