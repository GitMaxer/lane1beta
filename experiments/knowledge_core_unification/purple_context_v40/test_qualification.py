import unittest
from qualification import check_extra
def example():
    return dict(frames=4,zone_spike_cells=16,zone_positive_spikes=5,zone_weighted_positive_spikes=3,zone_frames_with_spikes=2,zone_frames_with_weighted_spikes=1,gate_zones=8,positive_gates=4,active_zone_count=4,gate_sum=4.)
class TestPreMesh(unittest.TestCase):
    def test_valid(self):check_extra(example())
    def test_gate_cannot_make_extra_spikes(self):
        x=example();x["zone_weighted_positive_spikes"]=6
        with self.assertRaises(ValueError):check_extra(x)
    def test_frame_inventory(self):
        x=example();x["zone_frames_with_spikes"]=5
        with self.assertRaises(ValueError):check_extra(x)
    def test_nonfinite_gate(self):
        x=example();x["gate_sum"]=float("nan")
        with self.assertRaises(ValueError):check_extra(x)
if __name__=="__main__":unittest.main()
