"""Actual KnowledgeBody-backed pairing, authority and revision regressions."""
import unittest
import numpy as np
from experiments.knowledge_core_unification.blue_operator_engine.hkb_adaptive_path import (
    verify_body_blob,EventRef,observation_packet,capture_pair,BoundBank,
    pack_field,unpack_field,PathSession,OutcomeSearch,InferredProgram)
from experiments.knowledge_core_unification.blue_operator_engine.benchmark_hkb_adaptive_path import (
    calibration,random_field,hidden_path,build_body,ref,trial_world,CHEM)
from experiments.knowledge_core_unification.hkb.lattice import Field
from experiments.knowledge_core_unification.hkb.body import KnowledgeBody


class TestHKBAdaptivePath(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cal,cls.banks,cls.truth,cls.records=calibration(13671)

    def test_exact_body_and_pair(self):
        verify_body_blob()
        r,b,a=self.records[0];p=capture_pair(self.cal,r)
        self.assertEqual(p.before,b);self.assertEqual(p.after,a);self.assertTrue(p.current(self.cal))
        self.assertEqual(p.forward_frame.events,p.reverse_frame.events)
        self.assertEqual(p.forward_frame.pins,p.reverse_frame.pins)
        wrong=EventRef(r.scope,r.context,r.time,r.predicate,"wrong-event",r.left,r.right,r.partition)
        with self.assertRaises(ValueError):capture_pair(self.cal,wrong)

    def test_64_typed_and_strong_transport_parity(self):
        b=random_field(np.random.default_rng(42),False)
        np.testing.assert_array_equal(pack_field(unpack_field(pack_field(b))),pack_field(b))
        bank=self.banks["north"]
        for path in (("0",),("0","1"),("1","0"),("1","0","2")):
            truth=hidden_path(b,self.truth["north"],path)
            self.assertEqual(bank.geometry(b,path),truth)
            self.assertEqual(bank.typed_path(b,path),truth)
            self.assertEqual(bank.typed_compiled(b,path),truth)
        self.assertFalse(InferredProgram("inferred_candidate_only",("0",),b).execution_permitted)

    def test_actual_outcome_unique_search(self):
        bank=self.banks["north"];b=random_field(np.random.default_rng(129),False)
        a=hidden_path(b,self.truth["north"],("0","1","2"))
        r=ref("north","path-111-3","measurement","actual-001","fit")
        body=build_body("actual-unique",[(r,b,a)],("measurement",))
        geo=OutcomeSearch(bank,body,"geometry");typed=OutcomeSearch(bank,body,"typed")
        self.assertEqual(geo.observe(r,CHEM[2]),typed.observe(r,CHEM[2]))
        self.assertEqual(geo.hypotheses,typed.hypotheses)
        for mode in ("geometry","typed"):
            g,n,_=bank.match_paths_vectorized(b,a,3,mode)
            self.assertEqual(g,geo.hypotheses[0]["paths"])
            self.assertEqual(n,84)
        self.assertEqual(geo.hypotheses[0]["status"],"inferred_unique")
        epoch=body._atlas.epoch
        p=geo.infer(r,CHEM[2])
        self.assertEqual(p.status,"inferred_candidate_only");self.assertEqual(p.field,a)
        self.assertFalse(p.execution_permitted)
        self.assertEqual(body._atlas.epoch,epoch)

    def test_before_after_revoked_after_choice_refuses(self):
        bank=self.banks["north"];b=random_field(np.random.default_rng(8),False)
        a=hidden_path(b,self.truth["north"],("0",))
        r=ref("north","path-000-1","measurement","actual-002","fit")
        body=build_body("actual-revoke",[(r,b,a)],("measurement",))
        old=capture_pair(body,r)
        s=PathSession(bank,body,seed=3)
        pending=s.choose(r,CHEM[0],1)
        body.revoke(old.pins[0])
        self.assertFalse(old.current(body))
        with self.assertRaises(ValueError):s.observe(pending)

    def test_local_revision_refusal_and_unrelated_pair(self):
        b=random_field(np.random.default_rng(17),False)
        a=hidden_path(b,self.truth["north"],("0",))
        r=ref("north","path-000-1","measurement","actual-003","fit")
        q=ref("south","path-000-1","measurement","actual-004","fit")
        body=build_body("actual-local",[(r,b,a),(q,b,a)],("measurement",))
        p=capture_pair(body,r);other=capture_pair(body,q)
        i,v,w=a.rows[0];changed=Field(((i,(v+1)%64,w),)+a.rows[1:])
        pin=p.pins[0];body.write(observation_packet(r,pin[2],b,changed,revision=1),expected_prior=0)
        self.assertFalse(p.current(body));self.assertTrue(other.current(body))
        with self.assertRaises(ValueError):body.revoke(pin)

    def test_wrong_chemistry_scope_refused(self):
        b=random_field(np.random.default_rng(17),False)
        r=ref("north","path-000-3","measurement","actual-005","fit")
        body=build_body("actual-chem",[(r,b,b)],("measurement",))
        s=PathSession(self.banks["north"],body)
        with self.assertRaises(ValueError):s.choose(r,CHEM[0],1)

if __name__=="__main__":unittest.main()
