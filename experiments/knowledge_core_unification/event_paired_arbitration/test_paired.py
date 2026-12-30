"""Contract tests, not native evidence."""
import unittest,hashlib
from paired import *
from experiment32 import evaluate,assess,summarize,research_decision

class TestPaired(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.X,cls.A,cls.R,cls.F,cls.V,cls.Q=layout()
    def model(self):
        X,A=self.X,self.A;Y=np.column_stack([X,X[:,0]*X[:,1]*3])
        m=RankShell(X,A,Y[A],{"bilinear":Y.copy(),"transport":Y*.3,"event_transport":-Y})
        em=EventMap(m,np.zeros((24,3)))
        g={r:Y[self.Q[i]] for i,r in enumerate(ROLES)}
        a=allocate(X,self.R,self.Q,m.query(self.Q),m.query(self.R),g,em)
        return a,m,em,g
    def test_partition_pairs(self):
        a,m,em,g=self.model()
        self.assertEqual(a,allocate(self.X,self.R,self.Q,m.query(self.Q),m.query(self.R),g,em))
        self.assertEqual(len(set(a["adaptation"]+a["certificate"])),8)
        self.assertEqual(a["pairs"],[a["adaptation"][:2],a["adaptation"][2:]])
        self.assertTrue(all(x<=LOCAL_RADIUS for x in a["pair_chord"]))
        self.assertTrue(set(a["adaptation"]+a["certificate"])<=set(self.R))
        for r in ROLES:self.assertEqual((len(a["roles"][r]["adaptation"]),len(a["roles"][r]["certificate"])),(2,2))
    def make_res(self,kind):
        a,m,em,g=self.model();f=m.query(a["adaptation"])["pred"]["rank_trust"]
        delta=np.full(f.shape,.01);events=np.zeros((4,3))
        if kind=="opposite":delta[1::2]*=-1
        if kind=="event_mismatch":events[1::2]=1
        if kind=="zero":delta[:]=0
        return PairedResidual(m,em,a,f+delta,events)
    def test_consistent_pairs(self):
        r=self.make_res("coherent");q=r.query(self.Q,"paired");base=r.query(self.Q,"frozen")
        self.assertTrue(all(p["accepted"] for p in r.pairs));mask=q["pair_support"].any(axis=1)
        self.assertTrue(mask.any());self.assertTrue((~mask).any())
        self.assertLess(rms(q["pred"]["rank_trust"][mask]-base["pred"]["rank_trust"][mask]-.01),
                        rms(np.full(base["pred"]["rank_trust"][mask].shape,.01)))
        np.testing.assert_array_equal(q["pred"]["rank_trust"][~mask],base["pred"]["rank_trust"][~mask])
    def test_opposite_and_zero_pairs_rejected(self):
        for case in ("opposite","zero"):
            r=self.make_res(case);self.assertFalse(any(p["accepted"] for p in r.pairs))
            np.testing.assert_array_equal(r.query(self.Q,"paired")["pred"]["rank_trust"],r.query(self.Q,"frozen")["pred"]["rank_trust"])
    def test_actual_event_mismatch_blocks(self):
        r=self.make_res("event_mismatch");self.assertFalse(any(p["accepted"] for p in r.pairs))
        np.testing.assert_array_equal(r.query(self.Q,"paired")["pred"]["rank_trust"],r.query(self.Q,"frozen")["pred"]["rank_trust"])
    def test_immutable_fit_and_independence(self):
        r=self.make_res("coherent");before=r.record()
        for ids in (self.Q,r.C,self.V["near"],self.V["far"]):r.query(ids,"paired")
        r.cert_event_match(np.zeros((4,3)))
        self.assertEqual(r.record(),before)
        with self.assertRaises(ValueError):r.E[0,0]=1.
        with self.assertRaises(ValueError):r.emap.all[0,0]=1.
    def test_record_and_pair_evidence_are_detached(self):
        a,m,em,g=self.model()
        f=m.query(a["adaptation"])["pred"]["rank_trust"]
        delta=np.full(f.shape,.02);delta[1::2]=-.01
        r=PairedResidual(m,em,a,f+delta,np.zeros((4,3)))
        baseline=r.query(self.Q,"paired")["pred"]["rank_trust"].copy()
        frozen=r.query(self.Q,"frozen")["pred"]["rank_trust"].copy()
        np.testing.assert_array_equal(baseline,frozen)
        record=r.record();original=r.record()
        for pair in record["pairs"]:
            pair["accepted"]=True;pair["reciprocal_gain"]=1.
            pair["indices"][0]=-1
        self.assertEqual(r.record(),original)
        self.assertFalse(any(pair["accepted"] for pair in r.pairs))
        np.testing.assert_array_equal(r.query(self.Q,"paired")["pred"]["rank_trust"],baseline)
        with self.assertRaises(TypeError):r.pairs[0]["accepted"]=True
        with self.assertRaises(TypeError):r.pairs[0]["indices"][0]=-1
        with self.assertRaises(AttributeError):r.pairs=[]
        for array in (r.I,r.C,r.E,r.res,r.events_error,r.emap.E,r.emap.err,r.emap.all):
            with self.assertRaises(ValueError):array.flags.writeable=True

    def test_event_map_oof(self):
        a,m,_,_=self.model()
        E=np.column_stack([self.X[self.A],np.ones(24)])
        e=EventMap(m,E)
        self.assertEqual(e.all.shape,(384,5))
        self.assertEqual(e.err.shape,(24,))
        self.assertGreaterEqual(e.width,EVENT_FLOOR32)
    def choice_fixture(self):
        X=self.X;f=int(self.F[0]);i,j=[int(i) for i in self.Q if l1(X[f],X[i])<=CERT_RADIUS][:2]
        g=np.array([.04,0.])
        def q(idx,p,variant):
            n=len(idx)
            return {"indices":np.array(idx),"pred":{"rank_trust":np.array(p)},"risk":np.zeros(n),"trusted":np.ones(n,dtype=bool),
                    "nearest":np.ones(n)*.4,"correction_rms":np.zeros(n),"adapt_neighbors":np.ones(n,dtype=int),
                    "adapt_nearest":np.ones(n)*.4,"variant":variant,"pair_support":np.tile([True,False],(n,1))}
        q0=q([i,j],[[.048,0.],[.054,0.]],"frozen");q1=q([i,j],[[.047,0.],g],"paired")
        c0=q([f],[[.05,0.]],"frozen");c1=q([f],[g],"paired")
        v0=evidence_rows(X,[f],c0["pred"]["rank_trust"],np.array([g]),[.04],[0.])
        v1=evidence_rows(X,[f],c1["pred"]["rank_trust"],np.array([g]),[.04],[0.])
        events=np.array([[True,False]])
        pq={"pred":np.array([.04,.04]),"upper":np.array([.05,.05])}
        return X,g,q0,q1,c0,c1,v0,v1,events,pq,i,j
    def test_arbitration_verified_switch(self):
        X,g,q0,q1,c0,c1,v0,v1,events,pq,i,j=self.choice_fixture()
        p=arbitrate(q0,q1,c0,c1,X,g,v0,v1,events,pq)
        self.assertTrue(p["switched"]);self.assertEqual(p["policy_index"],j);self.assertEqual(p["baseline_index"],i)
        self.assertTrue(p["arbitration_certificates"])
    def test_unsupported_exact_fallback(self):
        X,g,q0,q1,c0,c1,v0,v1,events,pq,i,j=self.choice_fixture()
        for ev in (np.zeros_like(events),np.array([[False,True]])):
            p=arbitrate(q0,q1,c0,c1,X,g,v0,v1,ev,pq)
            b=choice(q0,X,g,"frozen_target",v0,pq)
            self.assertFalse(p["switched"]);self.assertEqual(p["index"],b["index"]);self.assertEqual(p["permit"],b["permit"])
        v1[0]["protected"]=.11
        self.assertFalse(arbitrate(q0,q1,c0,c1,X,g,v0,v1,events,pq)["switched"])
    def test_weak_abstain_and_no_relaxation(self):
        X,g,q0,q1,c0,c1,v0,v1,events,pq,i,j=self.choice_fixture()
        self.assertFalse(arbitrate(q0,q1,c0,c1,X,np.zeros(2),v0,v1,events,pq)["permit"])
        pq["upper"][:]=.11
        self.assertFalse(arbitrate(q0,q1,c0,c1,X,g,v0,v1,events,pq)["permit"])
    def test_event_certificate_worse_rejected(self):
        X,g,q0,q1,c0,c1,v0,v1,events,pq,i,j=self.choice_fixture()
        c1["pred"]["rank_trust"][0]=[.06,0.]
        v1=evidence_rows(X,[v1[0]["index"]],c1["pred"]["rank_trust"],np.array([g]),[.04],[0.])
        self.assertFalse(arbitrate(q0,q1,c0,c1,X,g,v0,v1,events,pq)["switched"])
    def test_end_to_end_and_tamper(self):
        from morphogenesis import Trace,DKEY
        seed=DEV[0];q=np.ones(W)
        role=np.stack([np.roll(np.arange(1,W+1,dtype=float),1),np.roll(np.arange(1,W+1,dtype=float),3)])
        src=Source(SOURCE_ID,0,SCENE,(26,4,8,1),(4,1),hashlib.sha256(SCENE.encode()).hexdigest(),q,role,np.arange(1,W+1,dtype=float))
        rng=np.random.default_rng(seed*31+src.tokens[0]);baseline=rng.uniform(.44,.56,(T,W));baseline[:4]+=.04;baseline[4:]=.50
        def prepare(s):
            f,g=factors(s)
            return {"state":s,"root":"a"*64,"witness":src.witness,"start":0,"masked_sha":"b"*64,"anchor":pin(s),"atp":[f]*Z,"ado":[g]*Z}
        calls=[]
        def run(s,k,a):
            calls.append(k);ls={k:np.zeros((T,w)) for k,w in SHAPES.items()}
            ls["input"]=(baseline+a).astype(np.float32).astype(float);ls["source"][:]=0
            f,g=factors(s);ls["zone_atp"][:]=f;ls["zone_ado"][:]=g
            ls["mesh"][P-1,:D]=a[P-1,:D]*(f+g)
            c=prepare(s);t=Trace(seed,c["root"],c["anchor"],src.witness,c["anchor"],pin([s,a.tolist()]),tuple(range(1,T+1)),a,tuple(ls.items()))
            return ThresholdTape(t,np.zeros((T,Z,len(DKEY))))
        row,arms=evaluate(seed,src,prepare,run)
        self.assertEqual(row["arms"],4*24+2*(2+6+24+8+8+2+24))
        self.assertLess(max(i for i,k in enumerate(calls) if k.startswith("shell_anchor:")),min(i for i,k in enumerate(calls) if k.startswith("adaptation:")))
        
        # No blind panel may precede the inverse trials in its context.
        for st in INTERIOR:
            kk=list(arms[st])
            self.assertLess(max(i for i,k in enumerate(kk) if k.startswith("reference:")),min(i for i,k in enumerate(kk) if k.startswith("adaptation:")))
            self.assertEqual(sum(k.startswith("adaptation:") for k in kk),4)
            self.assertEqual(sum(k.startswith("certificate:") for k in kk),4)
            self.assertLess(max(i for i,k in enumerate(kk) if k.startswith("adaptation:")),min(i for i,k in enumerate(kk) if k.startswith("certificate:")))
            self.assertLess(max(i for i,k in enumerate(kk) if ":repeat" in k),min(i for i,k in enumerate(kk) if k.startswith("blind:")))
        for st in row["report"].values():
            for r in st["roles"].values():
                for p in r["modes"].values():
                    self.assertTrue(p["repeat_exact"]);self.assertAlmostEqual(p["physical"]["cost"],DOSE,places=14)
        raw={"seed":seed,"source":src.record(),"conditions":row["conditions"],
             "arms":{s:{k:t.record() for k,t in aa.items()} for s,aa in arms.items()}}
        recomputed=assess(raw);self.assertEqual(recomputed["report"],row["report"])
        # Exercise summaries on a structurally identical held fixture; not a native run.
        testrows=[row,{**row,"seed":HOLD[0]}];sm=summarize(testrows);self.assertIn("primary_gate",research_decision(sm))
        raw["conditions"]["cross32"]["masked_sha"]="f"*64
        with self.assertRaises(ValueError):assess(raw)

if __name__=="__main__":unittest.main()
