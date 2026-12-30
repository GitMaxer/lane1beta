"""Contract tests only, not native evidence."""
import unittest,hashlib
from residual import *
from experiment31 import evaluate,assess

class TestResidual(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.X,cls.A,cls.R,cls.F,cls.V,cls.Q=layout()
    def model(self):
        X,A=self.X,self.A
        Y=np.column_stack([X,X[:,0]*X[:,1]*3])
        return RankShell(X,A,Y[A],{"bilinear":Y.copy(),"transport":Y*.3,"event_transport":-Y}),Y
    def allocation(self):
        m,Y=self.model();g={r:Y[self.Q[i]] for i,r in enumerate(ROLES)}
        a=allocate(self.X,self.R,self.Q,m.query(self.Q),m.query(self.R),g)
        return a,m,Y,g
    def test_partition(self):
        X,A,R,V,Q=self.X,self.A,self.R,self.V,self.Q
        self.assertEqual((len(X),len(A),len(R),len(Q)),(384,24,48,304))
        sets=[set(A),set(R),set(Q),set(V["near"]),set(V["far"])]
        self.assertEqual(sum(map(len,sets)),len(set.union(*sets)))
        self.assertEqual(set.union(*sets),set(range(len(X))))
        np.testing.assert_allclose(np.sum(X*X,axis=1),DOSE,rtol=0,atol=1e-14)
    def test_allocate_split_deterministic(self):
        a,m,Y,g=self.allocation()
        self.assertEqual(a,allocate(self.X,self.R,self.Q,m.query(self.Q),m.query(self.R),g))
        self.assertEqual(len(set(a["adaptation"])),4);self.assertEqual(len(set(a["certificate"])),4)
        self.assertFalse(set(a["adaptation"])&set(a["certificate"]))
        self.assertTrue(set(a["adaptation"]+a["certificate"])<=set(self.R))
        for r in ROLES:
            self.assertEqual(len(a["roles"][r]["adaptation"]),2)
            self.assertEqual(len(a["roles"][r]["certificate"]),2)
            self.assertEqual(len(a["shortlist"][r]),16)
    def test_residual_improves_constant_local_shift(self):
        a,m,Y,g=self.allocation();i=a["adaptation"];c=a["certificate"];f=m.query(i)["pred"]["rank_trust"]
        delta=np.full(f.shape[1],.01);mod=ResidualModel(m,i,f+delta,c)
        q=mod.query(self.Q,"kernel");base=mod.query(self.Q,"frozen");guard=mod.query(self.Q,"guarded")
        mask=q["adapt_neighbors"]>0
        self.assertTrue(mask.any());self.assertTrue((~mask).any())
        pred=q["pred"]["rank_trust"];p0=base["pred"]["rank_trust"];pg=guard["pred"]["rank_trust"]
        truth=p0+delta
        self.assertLess(rms(pred[mask]-truth[mask]),rms(p0[mask]-truth[mask]))
        np.testing.assert_array_equal(pred[~mask],p0[~mask])
        self.assertTrue(np.all(guard["correction_rms"]<=q["correction_rms"]+1e-14))
        self.assertLessEqual(rms(pg[mask]-truth[mask]),rms(p0[mask]-truth[mask]))
    def test_zero_residual_no_change(self):
        a,m,Y,g=self.allocation();i=a["adaptation"];c=a["certificate"];mod=ResidualModel(m,i,m.query(i)["pred"]["rank_trust"],c)
        for k in PREDICTORS:np.testing.assert_array_equal(mod.query(self.Q,k)["pred"]["rank_trust"],m.query(self.Q)["pred"]["rank_trust"])
    def test_reject_overlap(self):
        a,m,Y,g=self.allocation();i=a["adaptation"];c=a["certificate"];y=m.query(i)["pred"]["rank_trust"]
        with self.assertRaises(ValueError):ResidualModel(m,i,y,[i[0]]+c[1:])
        with self.assertRaises(ValueError):ResidualModel(m,[int(self.A[0])]+i[1:],y,c)
    def test_immutable_fit_no_certificate_outcomes(self):
        a,m,Y,g=self.allocation();i=a["adaptation"];c=a["certificate"];y=m.query(i)["pred"]["rank_trust"]
        r=ResidualModel(m,i,y+.01,c);before=r.record();q=r.query(self.Q,"guarded")
        for idx in (c,self.V["near"],self.V["far"]):
            r.query(idx,"guarded")
        self.assertEqual(r.record(),before)
        np.testing.assert_array_equal(r.query(self.Q,"guarded")["pred"]["rank_trust"],q["pred"]["rank_trust"])
        with self.assertRaises(ValueError):r.res[0,0]=1.
    def setup_choice(self):
        X=self.X;f=int(self.F[0]);i=next(i for i in self.Q if l1(X[f],X[i])<=CERT_RADIUS)
        j=next(j for j in self.Q if l1(X[f],X[j])>CERT_RADIUS)
        idx=np.array([j,i]);g=np.array([.04,0.]);pred=np.array([g,g+np.array([.001,0.])])
        q={"indices":idx,"pred":{"rank_trust":pred},"risk":np.zeros(2),"trusted":np.ones(2,dtype=bool),"nearest":np.ones(2)*.4,
           "correction_rms":np.zeros(2),"adapt_neighbors":np.ones(2,dtype=int),"adapt_nearest":np.ones(2)*.4,"variant":"guarded"}
        p={"pred":np.array([.04,.04]),"upper":np.array([.05,.05])}
        v=evidence_rows(X,[f],np.array([g]),np.array([g]),[.04],[0.])
        return X,idx,g,q,p,v
    def test_independent_target_protected_choice(self):
        X,idx,g,q,p,v=self.setup_choice()
        c=choose(q,X,g,"residual_verified",v,p)
        self.assertEqual(c["policy_index"],idx[1])
        p["upper"][1]=.11
        d=choose(q,X,g,"residual_verified",v,p)
        self.assertTrue(d["forced_fallback"]);self.assertIsNone(d["policy_index"])
    def test_predicted_gate_unmodified(self):
        X,idx,g,q,p,v=self.setup_choice();q["pred"]["rank_trust"][1]=[.1,.1]
        z=choose(q,X,g,"residual_verified",v,p)
        self.assertTrue(z["forced_fallback"]);self.assertIsNone(z["policy_index"])
    def test_weak_and_protected_fail_closed(self):
        X,idx,g,q,p,v=self.setup_choice();v[0]["protected"]=.11
        self.assertFalse(choose(q,X,g,"residual_verified",v,p)["permit"])
        self.assertIsNone(choose(q,X,np.zeros(2),"residual_verified",v,p)["policy_index"])
    def test_state_guard(self):
        b={"state":"base","root":"a"*64,"witness":"b"*64,"start":5,"masked_sha":"c"*64,"anchor":"d"*64,"atp":[1.]*Z,"ado":[0.]*Z}
        f,g=factors("cross31");r={**b,"state":"cross31","anchor":"e"*64,"atp":[f]*Z,"ado":[g]*Z}
        state_receipt(r,b,"cross31")
        with self.assertRaises(ValueError):state_receipt({**r,"masked_sha":"f"*64},b,"cross31")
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
        self.assertEqual(row["arms"],4*24+2*(2+6+24+8+8+2+20))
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
        raw["conditions"]["cross31"]["masked_sha"]="f"*64
        with self.assertRaises(ValueError):assess(raw)

if __name__=="__main__":unittest.main()
