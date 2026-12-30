"""Stage3 contract tests. No native physical qualification implied."""
import json
import unittest
from dataclasses import replace
import numpy as np

from experiments.knowledge_core_unification.hmce.vsa2_projector.experience import (
    Witness, DiscoveryPolicy, discover, morph_split)
from experiments.knowledge_core_unification.hmce.vsa2_projector.grounding import Grounding, Key
from experiments.knowledge_core_unification.hmce.vsa2_projector.morph_benchmark import Stream, held
from experiments.knowledge_core_unification.hmce.vsa2_projector.semantic_atlas import Catalog, Refused, _sha
from experiments.knowledge_core_unification.hmce.vsa2_projector.bridge import grounded_navigation


class MorphContracts(unittest.TestCase):
    def setUp(self):
        self.s=Stream(2046);self.c=Catalog("morph-test")
    def test_blind_birth_fit_cal_test(self):
        s,c=self.s,self.c
        q=s.mixed((0,1),12)
        self.assertTrue(all(c.route(w.point,w.context).status=="unknown" for w in q))
        receipt=s.birth(c,(0,1))
        self.assertEqual(len(receipt["born"]),2)
        r=held(c,[(j,w) for j in (0,1) for w in s.samples(j,40)],s)
        self.assertEqual(r["wrong"],0);self.assertGreaterEqual(r["correct"],72)
    def test_no_inferred_or_cross_sensor_acquisition(self):
        s,c=self.s,self.c;before=c.digest()
        for change in ({"origin":"inferred"},{"sensor":"other"},{"context":"other"}):
            f=s.samples(0,72);f[0]=replace(f[0],**change)
            with self.assertRaises(Refused):
                discover(c,s.context,s.sensor,f,s.samples(0,32),s.samples(4,48))
            self.assertEqual(c.digest(),before)
    def test_replay_and_duplicate_source_refused(self):
        s,c=self.s,self.c
        f=s.samples(0,72);cal=s.samples(0,32);neg=s.samples(4,48)
        rejected=list(cal);rejected[0]=replace(rejected[0],source_sha=f[0].source_sha)
        with self.assertRaises(Refused):discover(c,s.context,s.sensor,f,rejected,neg)
        r=discover(c,s.context,s.sensor,f,cal,neg)
        self.assertEqual(len(r["born"]),1)
        before=c.digest()
        with self.assertRaises(Refused):discover(c,s.context,s.sensor,f,cal,neg)
        self.assertEqual(c.digest(),before)
    def test_guard_required_for_existing_chart(self):
        s,c=self.s,self.c;s.birth(c,(0,1));before=c.digest()
        with self.assertRaises(Refused):s.birth(c,(2,))
        self.assertEqual(c.digest(),before)
    def test_contrast_and_budget_refusal(self):
        s,c=self.s,self.c;before=c.digest()
        r=discover(c,s.context,s.sensor,s.samples(0,72),s.samples(0,32),[])
        self.assertFalse(r["born"]);self.assertEqual(c.digest(),before)
        with self.assertRaises(Refused):
            discover(c,s.context,s.sensor,s.samples(0,72),s.samples(0,32),s.samples(4,48),
                policy=DiscoveryPolicy(max_rows=64))
    def test_overlapping_birth_refuses_without_mutation(self):
        s,c=self.s,self.c;self.assertEqual(len(s.birth(c,(0,))["born"]),1)
        before=c.digest();guard=[w for w in s.samples(0,20) if c.route(w.point,w.context).status=="routed"]
        r=s.birth(c,(0,),guard)
        self.assertFalse(r["born"]);self.assertEqual(c.digest(),before)
    def test_auto_split_preserves_address(self):
        s,c=self.s,self.c
        ref=c.birth(s.context,[w.observation() for w in s.mixed((0,1),128)],
            [w.observation() for w in s.mixed((0,1),48)],[w.observation() for w in s.samples(4,48)])
        guards=[w for w in s.mixed((0,1),8) if c.route(w.point,w.context).status=="routed"]
        a=c.pin(ref,guards[0].observation());old=c.resolve(a)
        r=morph_split(c,s.context,s.sensor,s.mixed((0,1),160),s.mixed((0,1),64),
                      s.samples(4,48),protect=guards)
        self.assertEqual(len(r["accepted"]),1);self.assertNotIn(ref,c.active())
        self.assertEqual(c.resolve(a),old)
    def test_unimodal_split_refuses(self):
        s,c=self.s,self.c;s.birth(c,(0,));before=c.digest()
        guards=[w for w in s.samples(0,12) if c.route(w.point,w.context).status=="routed"]
        r=morph_split(c,s.context,s.sensor,s.samples(0,160),s.samples(0,80),
                        s.samples(4,48),protect=guards)
        self.assertFalse(r["accepted"]);self.assertEqual(c.digest(),before)


class GroundContracts(unittest.TestCase):
    def setUp(self):
        self.s=Stream(2047);self.c=Catalog("ground-test")
        self.s.birth(self.c,(0,1))
    def items(self,n):
        s=self.s
        return [(Key("item-"+str(i),s.context,("a","b"),1),s.samples(i%2,1)[0]) for i in range(n)]
    def test_superposition_joint_and_order(self):
        for width,n in ((256,3),(512,6)):
            m=Grounding(self.c.namespace,width)
            items=self.items(n);theta=m.theta();before=m.digest()
            m.append(self.c,items,expected_digest=before)
            self.assertNotEqual(before,m.digest());self.assertEqual(theta,m.theta())
            raw=json.loads(m.snapshot())["payload"]["segments"][0]
            self.assertEqual(len(raw["bundle"]),width)
            self.assertFalse(any("coords" in e or "point" in e for e in raw["entries"]))
            for k,w in items:
                self.assertLess(np.linalg.norm(np.asarray(m.read(self.c,k)["point"])-w.point),1e-8)
                self.assertEqual(m.read(self.c,replace(k,roles=k.roles[::-1]))["status"],"unknown")
                self.assertGreater(np.linalg.norm(m.basis(k)-m.basis(replace(k,roles=k.roles[::-1]))),1.)
            self.assertEqual(m.snapshot(),Grounding.restore(m.snapshot()).snapshot())
    def test_atomic_stale_replay_and_inference(self):
        m=Grounding(self.c.namespace,256);before=m.digest();items=self.items(2)
        with self.assertRaises(Refused):m.append(self.c,items,expected_digest="wrong")
        with self.assertRaises(Refused):
            m.append(self.c,[(items[0][0],replace(items[0][1],origin="inferred"))],expected_digest=before)
        self.assertEqual(m.digest(),before)
        m.append(self.c,items,expected_digest=before);after=m.digest()
        with self.assertRaises(Refused):m.append(self.c,items,expected_digest=after)
        self.assertEqual(m.digest(),after)
    def test_condition_and_capacity(self):
        m=Grounding(self.c.namespace,256,max_condition=1.01);before=m.digest()
        with self.assertRaises(Refused):m.append(self.c,self.items(2),expected_digest=before)
        with self.assertRaises(Refused):m.append(self.c,self.items(5),expected_digest=before)
        self.assertEqual(m.digest(),before)
    def test_refine_does_not_reinterpret(self):
        s,c=self.s,self.c;m=Grounding(c.namespace,256)
        items=self.items(2);m.append(c,items,expected_digest=m.digest())
        values=[m.read(c,k) for k,w in items]
        ref=c.route(s.w.centers[0],s.context).candidates[0].chart
        c.refine(ref,[w.observation() for w in s.samples(0,128)],
            [w.observation() for w in s.samples(0,48)],[w.observation() for w in s.samples(4,48)])
        self.assertEqual(values,[m.read(c,k) for k,w in items])
    def test_tampering_and_foreign_namespace(self):
        m=Grounding(self.c.namespace,256)
        items=self.items(2);m.append(self.c,items,expected_digest=m.digest())
        data=json.loads(m.snapshot());data["payload"]["segments"][0]["bundle"][0]+=1.
        with self.assertRaises(Refused):Grounding.restore(json.dumps(data))
        with self.assertRaises(ValueError):m.read(Catalog("other"),items[0][0])
    def test_separate_candidate_frame(self):
        m=Grounding(self.c.namespace,256)
        items=self.items(2);m.append(self.c,items,expected_digest=m.digest())
        k,w=items[0];before=self.c.digest();b=m.digest()
        packet=grounded_navigation(self.c,m,w.point,w.context,key=k,roles=("unknown-role",))
        self.assertEqual(packet["authority"],"candidate_only")
        self.assertEqual(packet["acquired_candidate"]["authority"],"candidate_only")
        self.assertEqual(packet["inferred_candidate"]["authority"],"inferred_only")
        self.assertIsNone(packet["factual_authority"]);self.assertFalse(packet["memory_write_grant"])
        json.dumps(packet,allow_nan=False)
        self.assertEqual(self.c.digest(),before);self.assertEqual(m.digest(),b)

if __name__=="__main__":unittest.main()
