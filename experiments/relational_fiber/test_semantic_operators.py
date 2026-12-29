"""RFC18: causal operator learning, recurrent credit, lineage and replay."""
from dataclasses import replace
import json
import unittest
import numpy as np

from semantic_atlas import PairSchema,_json
from semantic_genome import digest
from semantic_operators import (OperatorFrame,OperatorMemory,Observation,PersistentDecoderAtlas,
                                restore,MAX_HOPS,STATE_LIMIT)
from operator_audit import GramWorld,laws,LanguageWindows,learned_source,source_readback
from modularity_audit import transformed


def rehash(env):
    env["sha256"]=digest(env["payload"])
    return _json(env),env["sha256"]


class OperatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        f=OperatorFrame.coordinates(PairSchema(tuple(f"s{i}" for i in range(6)),.0005),
                                    "test-operator-frame",tuple((i,) for i in range(8)))
        g=GramWorld(f,1889);old,new,b,c=laws(1889,f.dim)
        m=OperatorMemory(f,policy="mixture")
        cls.fits=[]
        for action,M in (("a",old),("b",b),("a",new),("c",c),("noise",None)):
            parts=g.pairs(M)
            cls.fits.append((action,m.fit(action,*parts)))
        cls.frame=f;cls.blob,cls.sha=m.checkpoint();cls.old=old;cls.new=new;cls.b=b;cls.c=c
        cls.trained=m

    def setUp(self):
        self.m=restore(self.blob,expected_digest=self.sha,frame_id=self.frame.id)
        self.g=GramWorld(self.frame,5101)

    def path(self,actions=("a","a","b","c"),new=False):
        return self.g.path(actions,{"a":self.new if new else self.old,"b":self.b,"c":self.c})

    def test_svd_shared_direction_reuses_after_independent_calibration(self):
        rs=[r for _,r in self.fits]
        self.assertTrue(all(r["accepted"] for r in rs[:4]))
        self.assertEqual(len(self.m.directions),2)
        self.assertEqual(len(self.m.operators),4)
        self.assertEqual(len(self.m.actions["a"]),2)
        self.assertEqual(rs[0]["new_directions"],1)
        self.assertEqual(rs[1]["reused_directions"],1)
        self.assertEqual(rs[2]["reused_directions"],1)
        self.assertEqual(sum(r["fit_coefficients"] for r in rs[:4]),80)
        for _,r in self.fits:
            self.assertEqual(len(set(sum(r["partitions"],[]))),7)
        self.assertFalse(rs[-1]["accepted"])
        self.assertIn("no_calibrated_skill",rs[-1]["reasons"])
        self.assertEqual(self.m.checkpoint(),(self.blob,self.sha))

    def test_repeated_calibration_and_event_replay_rejected_before_change(self):
        # Reconstruct the genuine consumed evidence of an earlier fit.
        p=self.m.history[0]["parts"]
        parts=tuple(tuple((Observation.read(a),Observation.read(b)) for a,b in part) for part in p)
        with self.assertRaises(ValueError):self.m.fit("copied",*parts)
        self.assertEqual(self.m.checkpoint(),(self.blob,self.sha))
        x,y=self.path();t=self.m.issue(x,("a","a","b","c"),-.8);self.m.observe(t,y)
        with self.assertRaises(ValueError):self.m.issue(x,("a",))

    def test_duplicate_version_not_created(self):
        before=len(self.m.operators)
        r=self.m.fit("a",*self.g.pairs(self.old))
        self.assertFalse(r["accepted"]);self.assertIn("no_new_version_benefit",r["reasons"])
        self.assertEqual(len(self.m.operators),before)

    def test_unknown_action_and_horizon_fail_closed(self):
        x,y=self.path()
        with self.assertRaises(ValueError):self.m.issue(x,("unobserved",))
        with self.assertRaises(ValueError):self.m.issue(x,("a",)*(MAX_HOPS+1))
        self.assertIsNone(self.m.pending);self.assertEqual(self.m.checkpoint(),(self.blob,self.sha))

    def test_ordered_recurrence_noncommutative(self):
        x,y=self.path(("a","b"))
        t=self.m.issue(x,("a","b"),.7)
        op,other=(self.m.operators[k] for k in t.versions)
        forward=self.m._apply(other,self.m._apply(op,x.values))
        reverse=self.m._apply(op,self.m._apply(other,x.values))
        np.testing.assert_array_equal(forward,t.base_prediction)
        self.assertGreater(float(np.mean((forward-reverse)**2)),1e-8)
        self.m.observe(t,y)

    def test_group_counterfactual_replaces_all_repeated_occurrences(self):
        path=("a","b","a","a","c")
        x,y=self.path(path);t=self.m.issue(x,path,-.8)
        self.assertEqual(len(t.alternatives),1);action,rival,alt,radius=t.alternatives[0]
        self.assertEqual(action,"a");self.assertEqual(len(t.ablations),len(path))
        ks=tuple(rival if a=="a" else k for a,k in zip(path,t.versions))
        oracle,_,_,_=self.m._roll(x.values,ks)
        np.testing.assert_array_equal(oracle,alt)
        self.assertEqual(t.versions[0],t.versions[2]);self.assertEqual(t.versions[2],t.versions[3])
        self.assertEqual(len(self.m.credit),0)
        r=self.m.observe(t,y)
        self.assertEqual(r["credit_updates"],4)
        self.assertEqual(len(self.m.credit),4)
        self.assertEqual(len(r["ablation_delta"]),len(path))

    def test_mixture_uses_past_only_and_learns_endpoint_optimum(self):
        path=("a","a","b","c")
        x,y=self.path(path);t=self.m.issue(x,path,-.8)
        self.assertIsNotNone(t.mixture)
        self.assertEqual(t.mixture[-1],.5)
        self.assertFalse(self.m.mix_credit)
        _,rival,alt,_=t.alternatives[0]
        np.testing.assert_allclose(t.prediction,.5*(t.base_prediction+alt),atol=0.,rtol=0.)
        rec=self.m.observe(t,y)
        self.assertIsNotNone(rec["mix_target"])
        # Predicted coefficient moves toward the actual endpoint-optimal
        # coefficient, not a phase label or a hidden matrix.
        x,z=self.path(path);t2=self.m.issue(x,path,-.8)
        self.assertGreater((t2.mixture[-1]-.5)*(rec["mix_target"]-.5),0.)
        self.m.observe(t2,z)
        blob,h=self.m.checkpoint()
        other=restore(blob,expected_digest=h,frame_id=self.frame.id)
        self.assertEqual(other.checkpoint(),(blob,h))

    def test_mixture_does_not_expand_multiple_ambiguous_groups(self):
        r=self.m.fit("b",*self.g.pairs(2*np.eye(self.frame.dim)-self.b))
        self.assertTrue(r["accepted"],r)
        x,y=self.path(("a","b","a"));t=self.m.issue(x,("a","b","a"),.7)
        self.assertEqual(len(t.alternatives),2);self.assertIsNone(t.mixture)
        rec=self.m.observe(t,y);self.assertEqual(rec["credit_updates"],8)

    def test_invalid_terminal_and_second_issue_do_not_commit(self):
        x,y=self.path();t=self.m.issue(x,("a","a","b","c"),-.7)
        with self.assertRaises(ValueError):self.m.observe(t,replace(y,world="wrong"))
        with self.assertRaises(ValueError):self.m.issue(x,("a",))
        with self.assertRaises(ValueError):self.m.checkpoint()
        self.assertFalse(self.m.credit);self.assertFalse(self.m.mix_credit)
        rec=self.m.observe(t,y);blob=self.m.checkpoint()
        rec["loss"]=999.
        self.assertEqual(self.m.checkpoint(),blob)
        with self.assertRaises(ValueError):self.m.observe(t,y)

    def test_ticket_risk_fallback_and_no_invalid_counterfactual_credit(self):
        op=self.m.operators[self.m.actions["a"][-1]]
        mat=np.eye(self.frame.dim)+np.column_stack([self.m.directions[k].vector for k in op.directions])@op.decoder
        j=int(np.argmax(np.sum(np.abs(mat),axis=0)))
        v=(STATE_LIMIT-.01)*np.sign(mat[:,j]);v=np.tile(v,(2,1))
        x=Observation(self.frame.id,"bounded-risk",("r0","r1"),digest(["stress"]),v)
        t=self.m.issue(x,("a",),.8)
        self.assertFalse(t.issued);np.testing.assert_array_equal(t.prediction,x.values)
        self.assertEqual(t.alternatives,())
        r=self.m.observe(t,x);self.assertEqual(r["credit_updates"],0)

    def test_restore_rejects_rehashed_receipt_and_frame_substitution(self):
        x,y=self.path();t=self.m.issue(x,("a","a","b","c"),-.9);self.m.observe(t,y)
        blob,h=self.m.checkpoint()
        p=json.loads(blob);p["payload"]["journal"][-1]["receipt"]["loss"]+=1
        b,q=rehash(p)
        with self.assertRaises(ValueError):restore(b,expected_digest=q,frame_id=self.frame.id)
        p=json.loads(blob);p["payload"]["state_digest"]="1"*64
        b,q=rehash(p)
        with self.assertRaises(ValueError):restore(b,expected_digest=q,frame_id=self.frame.id)
        with self.assertRaises(ValueError):restore(blob,expected_digest=h,frame_id="2"*64)

    def test_frame_measurement_permutation_and_frozen_arrays(self):
        g=LanguageWindows(88);x,y,_=g.world(("swap_02",),24,holdout=True)
        np.testing.assert_array_equal(x.values[:,[2,1,0]],y.values)
        self.assertFalse(x.values.flags.writeable)
        self.assertFalse(g.frame.channels[0].vector.flags.writeable)
        with self.assertRaises(ValueError):self.m.issue(x,("a",))

    def test_dense_policy_matched_fit_and_no_direction_state(self):
        m=OperatorMemory(self.frame,factorization=False)
        r=m.fit("a",*self.g.pairs(self.old))
        self.assertTrue(r["accepted"]);self.assertEqual(r["mode"],"dense")
        self.assertFalse(m.directions);self.assertEqual(r["fit_coefficients"],72)
        blob,h=m.checkpoint();self.assertEqual(restore(blob,expected_digest=h,frame_id=self.frame.id).checkpoint(),(blob,h))


class SourceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.g,cls.source=learned_source(1807)
        cls.frame=OperatorFrame.from_modular(cls.source,(cls.source.charts[0].id,))

    def test_first_class_source_readouts_match_materialized_genes(self):
        a,b,_=transformed(self.g,"A",n=32)
        r=source_readback(self.source,a,b)
        self.assertGreaterEqual(r["readouts"],3)
        self.assertLess(r["max_difference"],2e-12)
        self.assertTrue(r["source_unchanged"])

    def test_nested_rfc17_source_pinned_and_preserved(self):
        before=self.source.checkpoint()
        m=OperatorMemory(self.frame,source=self.source)
        blob,h=m.checkpoint();r=restore(blob,expected_digest=h,frame_id=self.frame.id,source_digest=before[1])
        self.assertEqual(r.source_blob,before[0]);self.assertEqual(r.checkpoint(),(blob,h))
        self.assertEqual(self.source.checkpoint(),before)
        with self.assertRaises(ValueError):restore(blob,expected_digest=h,frame_id=self.frame.id)
        with self.assertRaises(ValueError):OperatorMemory(self.frame)

    def test_unbound_readout_cannot_execute(self):
        a,b,_=transformed(self.g,"A",n=12);atlas=PersistentDecoderAtlas(self.source)
        with self.assertRaises(ValueError):atlas.predict(a,b,("unknown",))


if __name__=="__main__":unittest.main()
