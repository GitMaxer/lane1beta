"""Contract tests: distinct evidence, coordinate support, abstention and replay."""
import unittest,hashlib
from navigation import *
from experiment29 import evaluate,assess

class TestNavigation(unittest.TestCase):
    def setUp(self):
        self.X,self.A,self.C,self.V,self.Q,self.pairs=layout()
    def test_layout(self):
        X,A,C,V,Q,p=self.X,self.A,self.C,self.V,self.Q,self.pairs
        self.assertEqual((len(X),len(A["maximin"]),len(A["paired"]),len(C),len(Q)),(384,24,24,8,332))
        self.assertEqual(len(set(A["maximin"])|set(A["paired"])),36)
        sets=[set(A["maximin"])|set(A["paired"]),set(C),set(V["near"]),set(V["far"]),set(Q)]
        self.assertEqual(sum(map(len,sets)),len(set.union(*sets)))
        self.assertEqual(set.union(*sets),set(range(len(X))))
        np.testing.assert_allclose(np.sum(X*X,axis=1),DOSE,rtol=0,atol=1e-14)
    def test_reproducible(self):
        X,A,C,V,Q,p=layout()
        np.testing.assert_array_equal(X,self.X);np.testing.assert_array_equal(C,self.C);np.testing.assert_array_equal(Q,self.Q)
        for k in A:np.testing.assert_array_equal(A[k],self.A[k])
        for k in V:np.testing.assert_array_equal(V[k],self.V[k])
        self.assertEqual(p,self.pairs)
    def test_pair_folds_and_support(self):
        A=self.A["paired"]
        for a,b in self.pairs:
            i,j=np.where(A==a)[0][0],np.where(A==b)[0][0]
            self.assertNotEqual(i%4,j%4)
            self.assertAlmostEqual(chord(self.X,[a],[b])[0],.4529108136578383)
        p=support(self.X,A,self.Q);m=support(self.X,self.A["maximin"],self.Q)
        self.assertLess(p["median_gap"],m["median_gap"]*.5)
        self.assertEqual(p["oof_in_trust_radius"],24)
    def test_geometry_quota(self):
        cov=coverage(self.X,self.Q,self.C,[])
        self.assertGreaterEqual(cov["geometric_fraction"],MIN_GEOMETRY_COVERAGE)
        self.assertEqual(cov["qualified_count"],0)
        allv=[{"u":self.X[i],"qualified":True} for i in self.C]
        self.assertEqual(coverage(self.X,self.Q,self.C,allv)["qualified_count"],cov["geometric_count"])
    def proposals(self):
        ix=self.Q[:2];X=self.X.copy()
        # Pick an action sufficiently separated in certificate norm.
        j=next(j for j in self.Q if l1(X[ix[0]],X[j])>CERT_RADIUS)
        ix=np.array([ix[0],j]);g=np.array([.01,0.])
        q={"indices":ix,"pred":{"rank_trust":np.array([g,g+np.array([.001,0.])])},
           "risk":np.zeros(2),"trusted":np.ones(2,dtype=bool),"nearest":np.ones(2)*.4}
        return X,ix,g,q
    def test_navigation_uses_only_qualified_mask(self):
        X,ix,g,q=self.proposals()
        valid=[{"qualified":True,"u":X[ix[1]]}]
        u=choose(q,X,g,"paired_rank",valid);v=choose(q,X,g,"paired_covered",valid)
        self.assertEqual(u["index"],ix[0]);self.assertFalse(u["permit"])
        self.assertEqual(v["index"],ix[1]);self.assertTrue(v["permit"])
        self.assertEqual(v["policy_index"],ix[1])
        valid[0]["qualified"]=False
        z=choose(q,X,g,"paired_covered",valid)
        self.assertTrue(z["forced_fallback"]);self.assertIsNone(z["policy_index"]);self.assertFalse(z["permit"])
    def test_untrusted_and_weak_fail_closed(self):
        X,ix,g,q=self.proposals();v=[{"qualified":True,"u":X[ix[1]]}]
        q["trusted"][1]=False
        p=choose(q,X,g,"paired_covered",v)
        self.assertTrue(p["forced_fallback"]);self.assertFalse(p["permit"])
        q["trusted"][1]=True
        p=choose(q,X,np.zeros(2),"paired_covered",v)
        self.assertIsNone(p["policy_index"]);self.assertIn("weak_target",p["abstention"])
    def test_predicted_error_guard(self):
        X,ix,g,q=self.proposals();v=[{"qualified":True,"u":X[ix[1]]}]
        q["pred"]["rank_trust"][1]=[.02,.02]
        p=choose(q,X,g,"paired_covered",v)
        self.assertFalse(p["permit"]);self.assertIn("predicted_error",p["abstention"])
    def test_independent_anchor_fits(self):
        X=self.X;Y=np.column_stack([X,X[:,0]*X[:,1]*3])
        F={"bilinear":Y.copy(),"transport":Y*.3,"event_transport":-Y}
        for A in self.A.values():
            m=RankShell(X,A,Y[A],F);before=m.record()
            for ix in (self.C,self.V["near"],self.V["far"],self.Q):m.query(ix)
            self.assertEqual(m.record(),before)
            for fold in m.fold_manifest:
                self.assertFalse(set(fold["train"])&set(fold["held"]))
                self.assertEqual(set(fold["train"])|set(fold["held"]),set(A))
        m=RankShell(X,self.A["paired"],Y[self.A["paired"]],F)
        changed=Y.copy();changed[self.C]*=100;changed[self.V["near"]]*=-100
        self.assertEqual(m.record(),RankShell(X,self.A["paired"],changed[self.A["paired"]],F).record())
    def test_state_guard(self):
        b={"state":"base","root":"a"*64,"witness":"b"*64,"start":5,"masked_sha":"c"*64,"anchor":"d"*64,"atp":[1.]*Z,"ado":[0.]*Z}
        f,g=factors("cross29");r={**b,"state":"cross29","anchor":"e"*64,"atp":[f]*Z,"ado":[g]*Z}
        state_receipt(r,b,"cross29")
        with self.assertRaises(ValueError):state_receipt({**r,"masked_sha":"f"*64},b,"cross29")
        with self.assertRaises(ValueError):state_receipt({**r,"ado":[.01]*Z},b,"cross29")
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
        self.assertEqual(row["arms"],4*24+2*(2+6+36+8+8+2+16))
        self.assertLess(max(i for i,k in enumerate(calls) if k.startswith("shell_anchor:")),min(i for i,k in enumerate(calls) if k.startswith("certificate:")))
        self.assertLess(max(i for i,k in enumerate(calls) if k.startswith("certificate:")),min(i for i,k in enumerate(calls) if k.startswith("reference:")))
        # No blind panel may precede the inverse trials in its context.
        for st in INTERIOR:
            kk=list(arms[st])
            self.assertLess(max(i for i,k in enumerate(kk) if ":repeat" in k),min(i for i,k in enumerate(kk) if k.startswith("blind:")))
        for st in row["report"].values():
            for r in st["roles"].values():
                for p in r["modes"].values():
                    self.assertTrue(p["repeat_exact"]);self.assertAlmostEqual(p["physical"]["cost"],DOSE,places=14)
        raw={"seed":seed,"source":src.record(),"conditions":row["conditions"],
             "arms":{s:{k:t.record() for k,t in aa.items()} for s,aa in arms.items()}}
        recomputed=assess(raw);self.assertEqual(recomputed["report"],row["report"])
        raw["conditions"]["cross29"]["masked_sha"]="f"*64
        with self.assertRaises(ValueError):assess(raw)

if __name__=="__main__":unittest.main()
