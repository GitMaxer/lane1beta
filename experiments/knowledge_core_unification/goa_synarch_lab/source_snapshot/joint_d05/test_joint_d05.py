import unittest
from joint_d05 import *
class Tests(unittest.TestCase):
    def test_four_actual_cases(self):
        r=run();self.assertEqual(len(r["cases"]),4)
        for x in r["cases"]:
            self.assertEqual(x["before"]["count"]["count"],0);self.assertEqual(x["after"]["count"]["count"],1)
            self.assertEqual(x["after"]["facts"],x["before"]["facts"]+1)
            self.assertIn(x["acquisition"]["new_row"],x["after"]["witness_ids"])
            self.assertEqual(x["acquisition"]["calls"],x["rank"])
            self.assertEqual(x["negative_control"]["calls"],x["rank"])
            self.assertTrue(x["negative_control"]["unchanged"]);self.assertTrue(x["sensor_cap"]["unchanged"])
            self.assertFalse(x["refusals"]["stale_yellow"]["complete"]);self.assertFalse(x["refusals"]["stale_count"]["verified"])
            self.assertEqual(x["refusals"]["wrong_context_yellow"]["values"],())
            self.assertFalse(x["refusals"]["forged_context_yellow"]["complete"])
    def test_unissued_and_wrong_type_never_revised(self):
        g=c01.geometry_world(SEEDS[0]);w,q,a,b,pool,_,_=logical_fixture(g);l=lease(w,"test",b,pool);s=FixtureSensor(l,pool[0])
        r=s.measure(pool[0])
        for bad in (replace(r,source="other"),replace(r,subject=q),replace(r,case_id="other"),replace(r,generation="old"),replace(r,scope_version="old")):
            z,status=author_revision(w,l,bad,s);self.assertEqual(z.version,w.version);self.assertNotEqual(status,"revised")
        self.assertRaises(ValueError,s.measure,q)
    def test_sensor_budget_zero_preserves_map(self):
        g=c01.geometry_world(SEEDS[1]);w,q,a,b,pool,_,_=logical_fixture(g);l=lease(w,"test",b,pool);s=FixtureSensor(l,pool[0])
        ww,rs,ev=acquire(w,l,s,pool,0);self.assertEqual(ww.version,w.version);self.assertEqual(s.calls,0);self.assertEqual(rs,[])
    def test_issued_negative_not_promoted_by_edit(self):
        g=c01.geometry_world(SEEDS[2]);w,q,a,b,pool,_,_=logical_fixture(g);l=lease(w,"test",b,pool);s=FixtureSensor(l,None)
        r=s.measure(pool[0]);z,status=author_revision(w,l,r,s);self.assertEqual(status,"not_positive_observation")
        z,status=author_revision(w,l,replace(r,status="positive"),s);self.assertEqual(status,"unissued_or_wrong_source");self.assertEqual(z.version,w.version)
if __name__=="__main__":unittest.main()
