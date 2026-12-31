import json,unittest
from dataclasses import replace
import numpy as np
from experiments.knowledge_core_unification.hmce.vsa2_projector.composition import Frame,Signature,Quartet,learn,held_report,chart_frame
from experiments.knowledge_core_unification.hmce.vsa2_projector.composition_topology import Topology,ChainEvent,Cue
from experiments.knowledge_core_unification.hmce.vsa2_projector.composition_benchmark import world
from experiments.knowledge_core_unification.hmce.vsa2_projector.semantic_atlas import _sha,Catalog
from experiments.knowledge_core_unification.hmce.vsa2_projector.resonant_binding import MetabolicState,ResonantMemory,learn_layout
from experiments.knowledge_core_unification.hmce.vsa2_projector.resonance_benchmark import episodes
from experiments.knowledge_core_unification.hmce.vsa2_projector.morph_benchmark import Stream
from experiments.knowledge_core_unification.hmce.vsa2_projector.grounding import Key
from experiments.knowledge_core_unification.hmce.vsa2_projector.bridge import composition_from_memory

HIGH=MetabolicState(.9,.1);LOW=MetabolicState(.5,.4);REST=MetabolicState(.1,.9)

class CompositionContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.first,cls.second,cls.p1,cls.p2,cls.pa,cls.ps,chain=world(2087)
        cls.top=Topology(cls.first.left.namespace)
        cls.a,cls.ar,cls.base=cls.top.install(cls.first,*cls.p1[:3],expected=cls.top.digest())
        cls.b,cls.br,cls.bas2=cls.top.install(cls.second,*cls.p2[:3],expected=cls.top.digest())
        cls.cal=chain("test-chain-cal",32);cls.held=chain("test-chain-held",32)
        cls.proof,cls.pr=cls.top.qualify_path(cls.a.digest,cls.b.digest,cls.cal,expected=cls.top.digest())
        cls.snapshot=cls.top.snapshot()
    def cues(self,e):
        return (Cue(self.first.left,e.left,e.sources[0]),Cue(self.first.right,e.right,e.sources[1]),Cue(self.second.right,e.side,e.sources[3]))
    def test_factorial_bilinear_and_baseline(self):
        r=held_report(self.a,self.base,self.p1[3])
        self.assertTrue(self.a.interaction_qualified);self.assertEqual(r["actual"]["pass"],48)
        self.assertLess(r["raw"]["interaction_rmse"],.001)
        self.assertGreater(r["additive"]["interaction_rmse"],.1)
    def test_rank_cap_no_unobserved_dimensions(self):
        from experiments.knowledge_core_unification.hmce.vsa2_projector.composition import fit_model
        m=fit_model(self.p1[0],self.p1[1],64,"additive")
        self.assertEqual(len(m.left.scales),4);self.assertEqual(len(m.right.scales),4)
    def test_native_event_prediction_preserves_batched_support(self):
        from experiments.knowledge_core_unification.hmce.vsa2_projector.native_event_credit_probe import raw_predictions
        q=self.p1[3][0]
        v,ls,rs=raw_predictions(self.a.model,q)
        for (left,right),value,support in zip(((q.left[0],q.right[0]),(q.right[0],q.left[0])),v,(ls,rs)):
            predicted, flag=self.a.model.predict(left,right)
            batch, flags=self.a.model.predict((left,),(right,))
            self.assertEqual(predicted.shape,(1,64));self.assertEqual(np.shape(flag),())
            self.assertEqual(flags.shape,(1,));self.assertEqual(batch.shape,(1,64))
            np.testing.assert_array_equal(predicted,batch)
            np.testing.assert_array_equal(value,batch[0]);self.assertEqual(bool(flag),support)

    def test_conditional_inverse(self):
        q=self.p1[3][0];r=self.a.decompose(q.right[0],q.outcomes[0],"left")
        self.assertTrue(self.a.inverse_left);self.assertTrue(self.a.inverse_right)
        self.assertEqual(r["status"],"candidate");self.assertLess(np.linalg.norm(np.asarray(r["point"])-q.left[0]),.001)
    def test_additive_no_spurious_interaction(self):
        x,r,b=learn(self.first,*self.pa[:3]);self.assertTrue(x.qualified);self.assertFalse(x.interaction_qualified);self.assertEqual(r["mode"],"additive")
    def test_shift_rejects_atomically(self):
        t=Topology(self.first.left.namespace);before=t.digest()
        x,r,b=t.install(self.first,*self.ps[:3],expected=before)
        self.assertFalse(x.qualified);self.assertEqual(t.digest(),before)
    def test_provenance_overlap_and_inferred(self):
        with self.assertRaises(ValueError):learn(self.first,self.p1[0],self.p1[0],self.p1[2])
        with self.assertRaises(ValueError):replace(self.p1[0][0],origin="inferred")
        with self.assertRaises(ValueError):replace(self.p1[0][0],sources=self.p1[0][0].sources[:7])
        with self.assertRaises(ValueError):held_report(self.a,self.base,self.p1[0])
        with self.assertRaises(ValueError):Cue(self.first.left,self.p1[0][0].left[0],"0"*64,"inferred")
    def test_qualified_chain_and_budget(self):
        p=self.top.evaluate_path(self.proof,self.held);self.assertEqual(p["passed"],32)
        e=self.held[0];before=self.top.digest()
        hi=self.top.navigate(self.cues(e),self.second.target,HIGH,"detached")
        self.assertEqual(hi["status"],"candidate");self.assertEqual(hi["operations"],2)
        self.assertLess(np.linalg.norm(np.asarray(hi["point"])-e.target),.001)
        for state in (LOW,REST):self.assertIsNone(self.top.navigate(self.cues(e),self.second.target,state,"detached")["point"])
        self.assertFalse(hi["memory_write_grant"]);self.assertEqual(self.top.digest(),before)
    def test_without_path_proof_no_chain(self):
        t=Topology(self.first.left.namespace)
        t.install(self.first,*self.p1[:3],expected=t.digest());t.install(self.second,*self.p2[:3],expected=t.digest())
        self.assertIsNone(t.navigate(self.cues(self.held[0]),self.second.target,HIGH,"detached")["point"])
    def test_stale_replay_and_path_immutable(self):
        t=Topology.restore(self.snapshot);before=t.digest()
        with self.assertRaises(ValueError):t.install(self.first,*self.pa[:3],expected="stale")
        with self.assertRaises(ValueError):t.install(self.first,*self.p1[:3],expected=before)
        with self.assertRaises(ValueError):t.qualify_path(self.a.digest,self.b.digest,self.cal,expected=before)
        self.assertEqual(t.digest(),before)
    def test_revision_and_snapshot_history(self):
        t=Topology.restore(self.snapshot);e=self.held[0];old=t.historical(self.a.digest).compose(e.left,e.right)
        new,_,_=t.install(self.first,*self.pa[:3],expected=t.digest())
        self.assertTrue(new.qualified);self.assertEqual(new.revision,2)
        self.assertEqual(t.historical(self.a.digest).compose(e.left,e.right),old)
        self.assertIsNone(t.navigate(self.cues(e),self.second.target,HIGH,"detached")["point"])
        restore=Topology.restore(t.snapshot());self.assertEqual(restore.digest(),t.digest())
        self.assertEqual(restore.historical(self.a.digest).compose(e.left,e.right),old)
        self.assertEqual(restore.evaluate_path(self.proof,self.held)["passed"],32)
    def test_tamper_and_immutable_cache(self):
        p=json.loads(self.snapshot);p["payload"]["operators"][0][1]["model"]["weights"][0][0]+=1
        with self.assertRaises(ValueError):Topology.restore(json.dumps(p))
        with self.assertRaises(ValueError):self.a.model.w.flags.writeable=True
    def test_scope_and_non_extrapolation(self):
        e=self.held[0]
        self.assertIsNone(self.a.compose(np.asarray(e.left)+100,e.right)["point"])
        with self.assertRaises(ValueError):self.top.navigate((self.cues(e)[0],self.cues(e)[0]),self.second.target,HIGH,"detached")
        self.assertIsNone(self.top.navigate(self.cues(e),self.second.target,HIGH,"foreign")["point"])
    def test_real_chart_memory_bridge(self):
        s=Stream(2059);c=Catalog("s6-memory")
        s.birth(c,(0,1));protect=[w for w in s.mixed((0,1),12) if c.route(w.point,w.context).status=="routed"];s.birth(c,(2,),protect)
        refs=[c.route(s.w.centers[k],s.context).candidates[0].chart for k in range(3)]
        self.assertEqual(len(set(refs)),3)
        frames=[chart_frame(c,r) for r in refs];sig=Signature(*frames,s.context,"local-add")
        centers=[np.asarray(c.chart(r).center) for r in refs]
        rng=np.random.default_rng(945);q=np.linalg.qr(rng.normal(size=(64,4)))[0]*.005
        def f(x,y):return centers[2]+q@(x+.6*y)
        parts=[]
        for part,n in enumerate((48,32,32)):
            group=[]
            for i in range(n):
                g=_sha(["bridge",part,i]);l=rng.uniform(-1,1,(2,4));r=rng.uniform(-1,1,(2,4))
                group.append(Quartet(sig,g,tuple(_sha([g,j]) for j in range(8)),tuple(centers[0]+q@x for x in l),
                                     tuple(centers[1]+q@y for y in r),tuple(f(x,y) for x in l for y in r)))
            parts.append(group)
        t=Topology(c.namespace);op,_,_=t.install(sig,*parts,expected=t.digest());self.assertTrue(op.qualified)
        fit,cal,held=episodes(2059,s.context);layout=learn_layout(c.namespace,s.context,fit,cal)
        m=ResonantMemory(c.namespace,s.context);m.install(layout,expected_digest=m.digest())
        x,y=np.full(4,.2),np.full(4,-.3);w=s.rows([centers[0]+q@x,centers[1]+q@y])
        keys=[Key("bridge-"+str(i),s.context,held[0].paths[i],1) for i in range(2)]
        report=m.append(c,list(zip(keys,w)),HIGH,expected_digest=m.digest());self.assertEqual(report["width"],256)
        before=(c.digest(),m.digest(),t.digest())
        z=composition_from_memory(c,t,m,keys,frames[2],HIGH,s.context)
        self.assertEqual(z["status"],"candidate");self.assertLess(np.linalg.norm(np.asarray(z["point"])-f(x,y)),.001)
        self.assertEqual(before,(c.digest(),m.digest(),t.digest()))
        self.assertIsNone(composition_from_memory(c,t,m,keys,frames[2],REST,s.context)["point"])
        c.refine(refs[0],[w.observation() for w in s.samples(0,128)],[w.observation() for w in s.samples(0,48)],[w.observation() for w in s.samples(4,48)])
        self.assertEqual(m.read(c,keys[0],HIGH)["status"],"candidate")
        self.assertEqual(composition_from_memory(c,t,m,keys,frames[2],HIGH,s.context)["status"],"frame_not_active")
if __name__=="__main__":unittest.main()
