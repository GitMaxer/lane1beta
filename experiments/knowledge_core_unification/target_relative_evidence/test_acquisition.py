"""Contract tests; not native evidence."""
import unittest,hashlib
from acquisition import *
from experiment30 import evaluate,assess

class TestAcquisition(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.X,cls.A,cls.R,cls.F,cls.V,cls.Q=layout()
    def model(self):
        X,A=self.X,self.A
        Y=np.column_stack([X,X[:,0]*X[:,1]*3])
        priors={"bilinear":Y.copy(),"transport":Y*.3,"event_transport":-Y}
        return RankShell(X,A,Y[A],priors),Y
    def test_partition(self):
        X,A,R,F,V,Q=self.X,self.A,self.R,self.F,self.V,self.Q
        self.assertEqual((len(X),len(A),len(R),len(Q),len(F)),(384,24,48,304,8))
        sets=[set(A),set(R),set(Q),set(V["near"]),set(V["far"])]
        self.assertEqual(sum(map(len,sets)),len(set.union(*sets)))
        self.assertEqual(set.union(*sets),set(range(len(X))))
        self.assertTrue(set(F)<=set(R))
        self.assertTrue(incidence(X,R,Q).any(axis=0).all())
        self.assertEqual(incidence(X,F,Q).any(axis=0).sum(),88)
        np.testing.assert_allclose(np.sum(X*X,axis=1),DOSE,rtol=0,atol=1e-14)
    def test_layout_repeat(self):
        X,A,R,F,V,Q=layout()
        for u,v in zip((X,A,R,F,Q),(self.X,self.A,self.R,self.F,self.Q),strict=True):np.testing.assert_array_equal(u,v)
        for k in V:np.testing.assert_array_equal(V[k],self.V[k])
    def test_active_allocation(self):
        m,Y=self.model();q=m.query(self.Q);qr=m.query(self.R)
        goals={r:Y[self.Q[i]] for i,r in enumerate(ROLES)}
        a=acquire(self.X,self.R,self.Q,q,qr,goals)
        self.assertEqual(a,acquire(self.X,self.R,self.Q,q,qr,goals))
        self.assertEqual(len(set(a["selected"])),8)
        self.assertTrue(set(a["selected"])<=set(self.R))
        for r in ROLES:
            self.assertEqual(len(a["allocation"][r]),4)
            self.assertEqual(len(a["shortlist"][r]),16)
            self.assertGreater(a["shortlist_covered"][r],0)
        self.assertFalse(set(a["allocation"][ROLES[0]])&set(a["allocation"][ROLES[1]]))
    def test_target_relative_rejects_high_amplitude(self):
        v=evidence_rows(self.X,[self.F[0]],np.array([[.2,0.]]),np.array([[.21,0.]]),[.04],[0.])
        e=target_evidence(v,np.array([.04,0.]))[0]
        self.assertTrue(e["qualified"]);self.assertFalse(e["target_qualified"])
        v=evidence_rows(self.X,[self.F[0]],np.array([[.04,0.]]),np.array([[.045,0.]]),[.12],[0.])
        e=target_evidence(v,np.array([.04,0.]))[0]
        self.assertTrue(e["target_qualified"]);self.assertFalse(e["protected_qualified"])
    def test_target_relative_denominator(self):
        v=evidence_rows(self.X,[self.F[0]],np.array([[.18,0.]]),np.array([[.12,0.]]),[.01],[0.])
        e=target_evidence(v,np.array([.07,0.]))[0]
        self.assertTrue(e["qualified"]);self.assertGreater(e["target_residual"],TARGET_RESIDUAL_MAX)
        self.assertFalse(e["target_qualified"])
    def test_protected_oof(self):
        m,Y=self.model();p=ProtectedModel(m,np.full(24,.07));r=p.query(self.Q)
        np.testing.assert_allclose(r["pred"],.07,atol=1e-14)
        np.testing.assert_allclose(r["upper"],.07,atol=1e-14)
        self.assertLess(p.record()["oof_rmse"],1e-14)
        with self.assertRaises(ValueError):p.y[0]=1
        with self.assertRaises(ValueError):ProtectedModel(m,np.full(24,-1.))
    def setup_choice(self):
        X=self.X;f=int(self.F[0]);i=next(i for i in self.Q if l1(X[f],X[i])<=CERT_RADIUS)
        j=next(j for j in self.Q if l1(X[f],X[j])>CERT_RADIUS)
        idx=np.array([j,i]);g=np.array([.04,0.]);pred=np.array([g,g+np.array([.001,0.])])
        q={"indices":idx,"pred":{"rank_trust":pred},"risk":np.zeros(2),"trusted":np.ones(2,dtype=bool),"nearest":np.ones(2)*.4}
        p={"pred":np.array([.04,.04]),"upper":np.array([.05,.05])}
        v=evidence_rows(X,[f],np.array([g]),np.array([g]),[.04],[0.])
        return X,idx,g,q,p,v
    def test_target_and_protected_choice(self):
        X,idx,g,q,p,v=self.setup_choice()
        a=choose(q,X,g,"fixed_rank",v,p);b=choose(q,X,g,"active_target",v,p);c=choose(q,X,g,"active_protected",v,p)
        self.assertEqual(a["index"],idx[0]);self.assertFalse(a["permit"])
        self.assertEqual(b["index"],idx[1]);self.assertTrue(b["permit"])
        self.assertEqual(c["policy_index"],idx[1])
        p["upper"][1]=.11
        d=choose(q,X,g,"active_protected",v,p)
        self.assertTrue(d["forced_fallback"]);self.assertIsNone(d["policy_index"])
        self.assertTrue(choose(q,X,g,"active_target",v,p)["permit"])
    def test_actual_protected_validator_and_weak_target(self):
        X,idx,g,q,p,v=self.setup_choice()
        v[0]["protected"]=.11
        self.assertFalse(choose(q,X,g,"active_protected",v,p)["permit"])
        self.assertTrue(choose(q,X,g,"active_target",v,p)["permit"])
        self.assertIsNone(choose(q,X,np.zeros(2),"active_target",v,p)["policy_index"])
    def test_predicted_error_guard(self):
        X,idx,g,q,p,v=self.setup_choice();q["pred"]["rank_trust"][1]=[.1,.1]
        z=choose(q,X,g,"active_target",v,p)
        self.assertTrue(z["forced_fallback"]);self.assertEqual(z["index"],idx[0]);self.assertIsNone(z["policy_index"])
    def test_fit_and_allocation_depend_only_on_anchors(self):
        m,Y=self.model();p=ProtectedModel(m,np.full(24,.04));before=m.record();side=p.record()
        for ix in (self.R,self.V["near"],self.V["far"],self.Q):
            m.query(ix);p.query(ix)
        self.assertEqual(m.record(),before);self.assertEqual(p.record(),side)
    def test_state_guard(self):
        b={"state":"base","root":"a"*64,"witness":"b"*64,"start":5,"masked_sha":"c"*64,"anchor":"d"*64,"atp":[1.]*Z,"ado":[0.]*Z}
        f,g=factors("cross30");r={**b,"state":"cross30","anchor":"e"*64,"atp":[f]*Z,"ado":[g]*Z}
        state_receipt(r,b,"cross30")
        with self.assertRaises(ValueError):state_receipt({**r,"masked_sha":"f"*64},b,"cross30")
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
        self.assertEqual(row["arms"],4*24+2*(2+6+24+16+8+2+20))
        self.assertLess(max(i for i,k in enumerate(calls) if k.startswith("shell_anchor:")),min(i for i,k in enumerate(calls) if k.startswith("certificate:")))
        
        # No blind panel may precede the inverse trials in its context.
        for st in INTERIOR:
            kk=list(arms[st])
            self.assertLess(max(i for i,k in enumerate(kk) if k.startswith("reference:")),min(i for i,k in enumerate(kk) if k.startswith("certificate:")))
            self.assertEqual(sum(k.startswith("certificate:fixed:") for k in kk),8)
            self.assertEqual(sum(k.startswith("certificate:active:") for k in kk),8)
            self.assertLess(max(i for i,k in enumerate(kk) if ":repeat" in k),min(i for i,k in enumerate(kk) if k.startswith("blind:")))
        for st in row["report"].values():
            for r in st["roles"].values():
                for p in r["modes"].values():
                    self.assertTrue(p["repeat_exact"]);self.assertAlmostEqual(p["physical"]["cost"],DOSE,places=14)
        raw={"seed":seed,"source":src.record(),"conditions":row["conditions"],
             "arms":{s:{k:t.record() for k,t in aa.items()} for s,aa in arms.items()}}
        recomputed=assess(raw);self.assertEqual(recomputed["report"],row["report"])
        raw["conditions"]["cross30"]["masked_sha"]="f"*64
        with self.assertRaises(ValueError):assess(raw)

if __name__=="__main__":unittest.main()
