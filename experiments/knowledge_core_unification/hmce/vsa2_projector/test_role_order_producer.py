"""Order-type contracts. All numerical labels are synthetic structure only."""
import unittest
from dataclasses import replace
from hashlib import sha256
import numpy as np
from experiments.knowledge_core_unification.hmce.vsa2_projector.role_order_producer import (
    Example,sequence_feature,fit,assess)
from experiments.knowledge_core_unification.hmce.vsa2_projector.role_order_benchmark import evaluate


def src(group,element):
    return sha256(f"{group}/{element}".encode()).hexdigest()


class OrderTypeContracts(unittest.TestCase):
    def setUp(self):
        self.x=np.eye(64)
        self.a=self.x[[0,1,2,3,0,4,1,5]]
        self.b=self.x[[0,1,2,3,1,4,0,5]]
    def test_numeric_views_preserve_order_and_equal_info_control(self):
        self.assertEqual(sequence_feature(self.a,"bag"),sequence_feature(self.b,"bag"))
        self.assertNotEqual(sequence_feature(self.a,"ordered"),sequence_feature(self.b,"ordered"))
        self.assertNotEqual(sequence_feature(self.a,"topology"),sequence_feature(self.b,"topology"))
        for mode in ("ordered","topology"):
            d=np.linalg.norm(np.asarray(sequence_feature(self.a,mode))-sequence_feature(self.b,mode))
            q=np.linalg.norm(np.asarray(sequence_feature(self.a,mode+"_recode"))-sequence_feature(self.b,mode+"_recode"))
            self.assertAlmostEqual(d,q,places=12)
        with self.assertRaises(ValueError):sequence_feature(self.a,"ordered_shuffled",permutation=np.zeros(8,int))
    def test_repeat_lane_qualified_filler_insertion(self):
        extra=np.concatenate([self.a[:3],self.x[20:21],self.a[3:]])
        self.assertEqual(sequence_feature(self.a,"topology"),sequence_feature(extra,"topology"))
        self.assertNotEqual(sequence_feature(self.a,"ordered"),sequence_feature(extra,"ordered"))
        self.assertIsNone(sequence_feature(self.x[:8],"topology"))
        self.assertIsNone(sequence_feature(np.repeat(self.x[:5],2,axis=0),"topology"))
    def panels(self):
        v=(sequence_feature(self.a,"ordered"),sequence_feature(self.b,"ordered"))
        fit_rows=[];cal_rows=[]
        for i in range(8):
            for j,label in enumerate(("a","b")):
                g=f"fit{i}";fit_rows.append(Example(g,src(g,j),v[j],label))
                q=f"cal{i}";cal_rows.append(Example(q,src(q,j),v[j],label))
            q=f"cal{i}";cal_rows.append(Example(q,src(q,2),tuple(np.zeros(64)),None))
        return fit_rows,cal_rows
    def test_calibration_collision_refuses_instead_of_wrong_admission(self):
        tr,ca=self.panels();m=fit(tr,ca)
        self.assertEqual(m.predict(tr[0].view).type_id,"a")
        self.assertEqual(m.predict(ca[2].view).status,"unknown")
        collisions=[replace(r,view=ca[0].view) if r.type_id is None else r for r in ca]
        self.assertIsNone(fit(tr,collisions).radius)
    def test_declared_source_overlap_refused(self):
        tr,ca=self.panels()
        for change in ({"source_sha":tr[0].source_sha},{"group":tr[0].group}):
            modified=list(ca);modified[0]=replace(modified[0],**change)
            with self.assertRaises(ValueError):fit(tr,modified)
    def test_absence_and_bad_numeric_view_fail_closed(self):
        tr,ca=self.panels();m=fit(tr,ca)
        self.assertEqual(m.predict(None).status,"unknown")
        with self.assertRaises(ValueError):sequence_feature(np.zeros((8,64)),"ordered")
        with self.assertRaises(ValueError):m.predict(np.full(64,np.nan))
    def test_held_scope_matched_controls(self):
        # Independent pure numerical panel; native-base benchmark is separate.
        table=np.random.default_rng(9001).normal(size=(2048,64))
        r=evaluate(table,8801)["tasks"]
        self.assertTrue(r["absolute"]["ordered"]["held_gate"])
        self.assertFalse(r["absolute"]["topology"]["gate_enabled"])
        self.assertFalse(r["absolute"]["bag"]["gate_enabled"])
        self.assertTrue(r["repeat_topology"]["topology"]["held_gate"])
        self.assertEqual(r["repeat_topology"]["topology"]["held"],
                         r["repeat_topology"]["topology_recode"]["held"])


if __name__=="__main__":
    unittest.main()
