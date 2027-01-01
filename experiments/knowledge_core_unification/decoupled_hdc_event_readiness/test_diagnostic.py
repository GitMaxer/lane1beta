"""Pure receipt-classification contracts; no claim of native execution."""
from types import SimpleNamespace
import unittest
import numpy as np
from . import diagnostic as d


class Array:
    def __init__(self,value): self.x=np.asarray(value)
    def detach(self): return self
    def cpu(self): return self
    def contiguous(self): return self
    def numpy(self): return self.x
    def tolist(self): return self.x.tolist()


def frame(*,supra=0,qualifying=0,other=0,metabolic=0,spike=False,valid=True,missing=False):
    row=dict(valid=valid,tick_id=7,nonfinite_count=0,cell_count=2,batch_size=1,supra_count=supra,
             qualifying_count=qualifying,other_supra_blocker_count=other,metabolic_blocked_supra_count=metabolic)
    return SimpleNamespace(tick_id=7,spikes_by_zone=Array([[[int(spike),0]],[[0,0]]]),mesh_final_source=Array([[0,-1]]) if spike else Array([[-2,-1]]),
                           active_zone_ids=(0,),zone_weights=Array([1.,0.]),refractory_dwell_by_zone={} if missing else {0:row},
                           chemistry=SimpleNamespace(tick_id=7,phase='awake',zone_state=Array([[1.,0.,0.],[1.,0.,0.]])))


class Classification(unittest.TestCase):
    def test_partition(self):
        cases=[(frame(),'no_supra_threshold'),(frame(supra=1,qualifying=1),'refractory_expiry_candidate'),
               (frame(supra=1,other=1,metabolic=1),'metabolic_supra_blocker'),(frame(supra=1,other=1),'other_supra_blocker'),
               (frame(supra=2,qualifying=1),'inconsistent_comparator'),(frame(missing=True),'unqualified_comparator'),
               (frame(valid=False),'unqualified_comparator'),(frame(spike=True),'zonal_spike')]
        for f,expected in cases:
            with self.subTest(expected=expected): self.assertEqual(d._frame(f)['classification'],expected)

    def test_recurrent_tag_not_zonal_evidence(self):
        f=d._frame(frame()); self.assertEqual(f['mesh_zonal_tags'],0);self.assertEqual(f['mesh_recurrent_tags'],1)

    def test_preregistered_protocol(self):
        self.assertEqual(d.WINDOWS,(4,8,16,32));self.assertEqual(len(d.HELD),4)
        self.assertTrue(set(d.SEEDS).isdisjoint(d.baseline.SEEDS))

if __name__=='__main__':unittest.main()
