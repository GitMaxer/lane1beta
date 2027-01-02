"""Amortized policy cold-start and prospective feedback tests."""
import os
import unittest
from pathlib import Path

try:
    from . import benchmark_amortized_routing as a
    from . import benchmark_amortized_drift_control as d
except ImportError:
    import benchmark_amortized_routing as a
    import benchmark_amortized_drift_control as d


class FeedbackTests(unittest.TestCase):
    def test_drift_alarm_never_reads_oracle_label(self):
        row={"size":2,"n":10,"complete":False,"independent_cert":False,"quality":1.}
        altered=dict(row,quality=0.,optimum=999)
        for objective in("incumbent","maximum","certificate"):
            self.assertEqual(a.observed_poor(row,objective,.7),a.observed_poor(altered,objective,.7))
        self.assertTrue(a.observed_poor(row,"incumbent",.7))
        self.assertFalse(a.observed_poor(dict(row,independent_cert=True),"certificate"))
        self.assertFalse(a.observed_poor(dict(row,complete=True),"maximum"))


CORE=os.environ.get("GOA_HKB_CORE_PATH","")


@unittest.skipUnless(CORE and Path(CORE).is_file(),"pinned HKB U15 source not supplied")
class ActualEpisodeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.h=a.cq.load_actual(CORE)

    def test_one_compile_and_cold_start_charge(self):
        eps=a.episodes(self.h,(115001,),a.NOVEL_REGIMES)
        for ep in eps:
            result=a.run_episode(ep,"maximum","compiled_shape")
            self.assertEqual(result["queries"],a.EP_LEN)
            self.assertLessEqual(result["work"],result["cap"])
            self.assertLessEqual(result["compile_fee"],result["cold_work"])
            self.assertLessEqual(result["compile_fee"]+result["monitor_fee"],result["selection_work"])
            self.assertEqual(len(set(result["solvers"])),1)
            self.assertAlmostEqual(result["quality_sum"],result["cold_quality"]+result["post_cold_quality_sum"])
            self.assertAlmostEqual(result["quality_sum"],result["pre_shift_quality"]+result["post_shift_quality"])

    def test_empty_model_offline_zero_fee(self):
        ep=a.episodes(self.h,(115003,),a.NOVEL_REGIMES)[0]
        table=a.cr.CliqueSwitch.fit("core_color",[])
        baseline=a.run_episode(ep,"maximum","core_color")
        learned=a.run_episode(ep,"maximum","learned",anchor="core_color",table=table,robust=True,drift=True)
        self.assertEqual(learned["compile_fee"],0)
        self.assertEqual(learned["monitor_fee"],0)
        self.assertEqual(learned["quality_sum"],baseline["quality_sum"])
        self.assertEqual(learned["work"],baseline["work"])
        self.assertEqual(learned["reason"],"offline_inactive")

    def test_complete_episode_gate_and_fresh_shift_safety(self):
        r=a.run(self.h)
        self.assertEqual(r["protocol"]["episodes_per_split"],32)
        self.assertEqual(r["protocol"]["held_queries"],256)
        for objective in a.cq.OBJECTIVES:
            for split in("gate_controls","held_diagnostic"):
                rows=r[split][objective]
                self.assertEqual(len({x["build_work"]for x in rows.values()}),1)
                for x in rows.values():
                    self.assertEqual(x["unsafe_episodes"],0)
                    self.assertEqual(x["cap_violations"],0)
                    self.assertLessEqual(x["compile_fee"]+x["monitor_fee"],x["selection_work"])
                if not r["gate"][objective]["offline_safe_active"]:
                    self.assertEqual(rows["amortized_safe"]["compile_fee"],0)
                    self.assertEqual(rows["amortized_safe_drift"]["monitor_fee"],0)
            for p,by_shift in r["held_by_shift"][objective].items():
                self.assertEqual(sum(x["episodes"]for x in by_shift.values()),32)

    def test_separate_prospective_drift_control(self):
        r=d.run(self.h)
        self.assertTrue(r["protocol"]["no_fit_or_gate_change"])
        self.assertEqual(r["protocol"]["queries"],256)
        observed=0
        for objective,block in r["results"].items():
            for x in block["summary"].values():
                self.assertEqual(x["unsafe_episodes"],0)
                self.assertEqual(x["cap_violations"],0)
            monitored=block["summary"]["compiled_shape_drift"]
            observed+=monitored["drift_fallbacks"]
            self.assertLessEqual(monitored["compile_fee"]+monitored["monitor_fee"],monitored["selection_work"])
        self.assertGreater(observed,0)


if __name__=="__main__":
    unittest.main()
