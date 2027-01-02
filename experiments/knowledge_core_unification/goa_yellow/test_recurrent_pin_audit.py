import os,unittest
from unittest.mock import patch
from . import benchmark_recurrent_diagnostics as cold
from . import benchmark_recurrent_reuse as qreuse
from . import benchmark_recurrent_both as both
from . import benchmark_deadline_outputs as deadlines
@unittest.skipUnless(os.environ.get('GOA_HKB_CORE_PATH'),'actual pinned HKB required')
class PinAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.h=cold.load_core(os.environ['GOA_HKB_CORE_PATH']);cls.b=cold.bind_hkb_read(cls.h.read)
    def test_predecessor_cold_and_q_reuse_precheck_actual_combined_issue_cost(self):
        for rt_type,seed in ((cold.Runtime,351101),(qreuse.ReusedRuntime,361101)):
            ep=cold.make(self.b,self.h,seed,0,24576,'fit');rt=rt_type(self.b,ep);common=ep.ecase[4];self.assertGreater(common,1)
            with patch.object(cold,'args_for',side_effect=AssertionError('underfunded issue must not run')):
                rt.action('E',common-1,False)
            self.assertEqual(rt.work,common-1);self.assertFalse(rt.state['E'].valid)
    def test_both_bounded_pin_attempt_below_declared_fee(self):
        ep=cold.make(self.b,self.h,363101,0,24576,'fit');rt=both.BothRuntime(self.b,ep);orig=both.caller_catalog_pin;caps=[]
        def checked(*a,**kw):
            caps.append(kw['budget'].max_work_units);return orig(*a,**kw)
        with patch.object(both,'caller_catalog_pin',side_effect=checked):rt.action('E',1,False)
        self.assertEqual(caps,[1]);self.assertEqual(rt.work,1);self.assertFalse(rt.pin_paid)
    def test_deadline_bounded_pin_attempt_below_declared_fee(self):
        ep=cold.make(self.b,self.h,365101,0,24576,'fit');rt=deadlines.DeadlineRuntime(self.b,ep);orig=deadlines.caller_catalog_pin;caps=[]
        def checked(*a,**kw):
            caps.append(kw['budget'].max_work_units);return orig(*a,**kw)
        with patch.object(deadlines,'caller_catalog_pin',side_effect=checked):rt.submit('E1',1)
        self.assertEqual(caps,[1]);self.assertEqual(rt.work,1);self.assertFalse(rt.pin_paid)
if __name__=='__main__':unittest.main()
