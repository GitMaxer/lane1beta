import copy,unittest
from qualification import describe,check_window
def sample():
    e=dict(cells=4,down=2,refractory=1,atp_eligible=3,atp_sum=2.8,metabolic_gate_cells=4)
    return dict(clock=4,onset=True,before=e,after=copy.deepcopy(e),summary=dict(frames=4,observed_mesh_cells=16,zonal_proposals=3,final_zonal=2,mesh_active=6,zonal_event_frames=1,positive_cortical_summary_cells=3,cortical_summary_cells=4))
class TestWindow(unittest.TestCase):
    def test_inventory(self):
        z=describe([sample(),sample()])
        self.assertEqual(z["ticks"],8);self.assertEqual(z["final_zonal"],4);self.assertEqual(z["before"]["down"],.5)
    def test_empty(self):self.assertEqual(describe([]),{"windows":0})
    def test_clock_mismatch(self):
        z=sample();z["clock"]=3
        with self.assertRaises(ValueError):check_window(z)
    def test_invalid_source_count(self):
        z=sample();z["summary"]["final_zonal"]=17
        with self.assertRaises(ValueError):check_window(z)
    def test_invalid_physiology(self):
        z=sample();z["before"]["down"]=5
        with self.assertRaises(ValueError):check_window(z)
if __name__=="__main__":unittest.main()
