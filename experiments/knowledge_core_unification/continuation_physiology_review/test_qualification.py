import copy,json,unittest
from qualify import BASE,summarize,run
class Tests(unittest.TestCase):
    def test_exact_native_receipt_reconstruction(self):
        r=run();self.assertEqual(r['matched_pulse_pool_steps'],320);self.assertFalse(r['release_permitted']);self.assertEqual(r['observed']['ado/ado_late']['free_joint_exact'],8);self.assertEqual(r['observed']['ado/ado_early']['free_joint_event'],0)
    def test_unmatched_physical_state_refused(self):
        d=json.loads((BASE/'current-role-continuation-single-pulse/summary.json').read_text());d['mechanisms']['ado']['arms']['ado_late']['groups']['free/all']['pulse_state_input_exact']-=1
        with self.assertRaisesRegex(ValueError,'unmatched source'):summarize(d)
if __name__=='__main__':unittest.main()
