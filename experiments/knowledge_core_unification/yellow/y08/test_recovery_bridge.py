import unittest
from types import SimpleNamespace as NS
import recovery_bridge as rb
from tools.probes.native_full_vocab_retention import verify_window_receipt
class RecoveryBridgeTests(unittest.TestCase):
    def fixture(self,full=False):
        windows=[dict(tick_before=4,tick_after=6,frame_ticks=[5,6],actual_ticks=2,final_zonal_event=False),dict(tick_before=6,tick_after=7,frame_ticks=[7],actual_ticks=1,final_zonal_event=True)]
        core=NS(life=NS(cfg=NS(language_full_window=full)))
        o=NS(zone_event_frames=[NS(tick_id=t) for t in ([5,6,7]if full else [7])],dwell_telemetry=dict(recovery_windows=[dict(window=i,actual_ticks=w['actual_ticks'],final_zonal_event=w['final_zonal_event'])for i,w in enumerate(windows)],recovery_extra_windows_used=1,recovery_total_ticks=3))
        return core,o,windows
    def test_exact_pinned_scope_and_restore(self):
        old=rb.rt.NativeTokenScope.scope
        with rb.scope() as pin:
            self.assertEqual(len(pin),64);self.assertIsNot(rb.rt.NativeTokenScope.scope,old)
            with self.assertRaises(RuntimeError):rb.compile_scope()
        self.assertIs(rb.rt.NativeTokenScope.scope,old)
    def test_suffix_and_full_observed_clock(self):
        for full in (False,True):
            c,o,ws=self.fixture(full)
            self.assertEqual(verify_window_receipt(c,o,ws,4,7,1),([5,6,7] if full else [7],[5,6,7]))
    def test_no_invented_ticks_and_budget(self):
        c,o,ws=self.fixture()
        for bad in ([ws[1]],[dict(ws[0],frame_ticks=[5,5]),ws[1]]):
            with self.assertRaises(RuntimeError):verify_window_receipt(c,o,bad,4,7,1)
        with self.assertRaises(RuntimeError):verify_window_receipt(c,o,ws,4,7,0)
    def test_wrong_decoder_suffix_or_telemetry_refused(self):
        c,o,ws=self.fixture();o.zone_event_frames=[NS(tick_id=t)for t in [5,6,7]]
        with self.assertRaises(RuntimeError):verify_window_receipt(c,o,ws,4,7,1)
        c,o,ws=self.fixture();o.dwell_telemetry['recovery_total_ticks']=99
        with self.assertRaises(RuntimeError):verify_window_receipt(c,o,ws,4,7,1)
if __name__=='__main__':unittest.main()
