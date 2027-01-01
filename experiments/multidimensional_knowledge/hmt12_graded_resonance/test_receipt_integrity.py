"""Wave21 complete registered campaign, fail-closed under -O."""
import copy
import subprocess
import sys
import unittest
from unittest.mock import patch
from experiments.multidimensional_knowledge.hmt12_graded_resonance import verify_receipt as v

def fixture(full=True):
    forms=[(i%8,(i*3+1+i//8)%8) for i in range(24 if full else 3)]
    groups=[]; campaigns=[]
    for rotation in ((3,97) if full else (3,)):
        raw=[]; attempts=[]
        for i,(a,b) in enumerate(forms):
            tick=i+9
            raw.append(dict(boundary=dict(previous=dict(token=a),initial=dict(token=b),post=dict(tick=tick)),observation=None,evaluation=None))
            attempts.append(dict(tick=tick,form=[a,b],work_ticks=0,status="no_complete_fp32_ladder"))
        groups.append(dict(rotation=rotation,records=raw))
        campaigns.append(dict(rotation=rotation,attempts=attempts,observed=0,probe_ticks=0))
    return dict(origin="native",horizon=v.g.HORIZON,pulse_schedules=v.t._json_data(v.g.PULSES),target=7,
        full_excludes_first_three_hmt11_ready_boundaries=full,raw_records=groups,campaigns=campaigns)

class CompleteReceipt(unittest.TestCase):
    def test_registered_refused_form(self):
        for full in (True,False):
            z=v.verify(fixture(full));self.assertEqual((z["verified_frames"],z["verified_boundaries"]),(0,0))
    def test_omissions_and_extra(self):
        for mut in (
            lambda z:z["raw_records"].pop(),
            lambda z:z["campaigns"].append(copy.deepcopy(z["campaigns"][0])),
            lambda z:(z["raw_records"].clear(),z["campaigns"].clear()),
            lambda z:(z["raw_records"][0]["records"].pop(),z["campaigns"][0]["attempts"].pop()),
            lambda z:z["campaigns"][1].update(rotation=3),
            lambda z:z["campaigns"][0]["attempts"][0].update(form=[1,1]),
            lambda z:z["campaigns"][0]["attempts"][0].update(status="observed"),
            lambda z:z["campaigns"][0]["attempts"][0].update(work_ticks=1)):
            with self.subTest(mut=mut):
                z=fixture();mut(z)
                with self.assertRaises(AssertionError):v.verify(z)
    def test_observed_row_bound_to_summary(self):
        z=fixture(False);a=z["campaigns"][0]["attempts"][0];a.update(status="observed",work_ticks=v.g.WORK,evaluation="no_qualified_graded_hypothesis",address=[0,1],locked=False)
        z["campaigns"][0].update(observed=1,probe_ticks=v.g.WORK);z["raw_records"][0]["records"][0].update(observation={},evaluation={})
        with patch.object(v,"inspect_record",return_value=dict(evaluation=a["evaluation"],verified_frames=v.g.WORK,plane=[0,1],locked=False)):
            self.assertEqual(v.verify(z)["verified_frames"],v.g.WORK)
            a["address"]=[1,0]
            with self.assertRaises(AssertionError):v.verify(z)
    def test_optimized_python_refuses(self):
        code="from experiments.multidimensional_knowledge.hmt12_graded_resonance.verify_receipt import verify; verify({})"
        result=subprocess.run([sys.executable,"-O","-c",code],capture_output=True,text=True)
        self.assertNotEqual(result.returncode,0);self.assertIn("requires Python assertions enabled",result.stderr)
