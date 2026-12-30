"""Synthetic and receipt contract tests, not native evidence."""
import unittest,hashlib
from ranking import *
from experiment28 import evaluate,assess

class TestRanking(unittest.TestCase):
    def setUp(self):
        self.X,self.A,self.V,self.Q=shell()
        self.Y=np.column_stack([self.X,self.X[:,0]*self.X[:,1]*3])
        self.F={"bilinear":self.Y.copy(),"transport":self.Y*.3,"event_transport":-self.Y}
    def model(self):return RankShell(self.X,self.A,self.Y[self.A],self.F)
    def test_shell_disjoint(self):
        self.assertEqual((len(self.X),len(self.A),len(self.V),len(self.Q)),(384,24,8,352))
        self.assertEqual(set(self.A)|set(self.V)|set(self.Q),set(range(384)))
        self.assertFalse(set(self.A)&set(self.V));self.assertFalse(set(self.A)&set(self.Q));self.assertFalse(set(self.V)&set(self.Q))
        np.testing.assert_allclose(np.sum(self.X*self.X,axis=1),DOSE,rtol=0,atol=1e-14)
    def test_shell_reproducible(self):
        for a,b in zip(shell(),shell(),strict=True):np.testing.assert_array_equal(a,b)
    def test_concordance(self):
        self.assertEqual(concordance([1,2,3],[1,2,3]),{"score":1.,"pairs":3})
        self.assertEqual(concordance([3,2,1],[1,2,3]),{"score":0.,"pairs":3})
        self.assertEqual(concordance([1,1,1],[1,2,3]),{"score":.5,"pairs":3})
        self.assertEqual(concordance([1,2,3],[0,0,0]),{"score":None,"pairs":0})
    def test_folds(self):
        m=self.model();held=[]
        for f in m.fold_manifest:
            self.assertEqual(len(f["held"]),6);self.assertEqual(len(f["train"]),18)
            self.assertFalse(set(f["held"])&set(f["train"]));held.extend(f["held"])
        self.assertEqual(sorted(held),sorted(self.A))
    def test_exact_prior(self):
        m=self.model();self.assertEqual(m.forward_variant,"bilinear");self.assertEqual(m.rank_variant,"bilinear")
        self.assertAlmostEqual(m.calibration["bilinear"]["forward_rms"],0,places=14)
        self.assertEqual(m.calibration["bilinear"]["rank_concordance"],1.)
        np.testing.assert_allclose(m.query(self.Q)["pred"]["rank_trust"],self.Y[self.Q],atol=1e-14)
    def test_immutable_evidence(self):
        m=self.model();a=m.record()
        for q in (self.V,self.Q):m.query(q)
        self.assertEqual(m.record(),a)
        with self.assertRaises(ValueError):m.Y[0,0]=100.
    def test_held_outcomes_do_not_choose(self):
        m=self.model();q=m.query(self.Q);g=self.Y[self.Q[0]]
        for mode in MODES:
            one=choose(q,self.X,g,mode,[])
            v=[{"qualified":True,"u":one["u"]}]
            two=choose(q,self.X,g,mode,v)
            self.assertEqual(one["index"],two["index"]);self.assertFalse(one["certificate"]);self.assertTrue(two["certificate"])
    def test_trust_first_and_fail_closed(self):
        X=self.X[:2];q={"pred":{m:np.array([[0.,0.],[.05,0.]]) for m in MODES},
            "risk":np.array([.0,.0]),"trusted":np.array([False,True]),"nearest":np.array([.9,.2]),"indices":np.array([0,1])}
        v=[{"qualified":True,"u":X[1].tolist()}];g=np.array([.001,0.])
        self.assertEqual(choose(q,X,g,"rank_trust",v)["index"],1)
        self.assertEqual(choose(q,X,g,"shell_rank",v)["index"],0)
        q["trusted"][:]=False
        self.assertFalse(choose(q,X,g,"rank_trust",v)["permit"])
    def test_weak_reference(self):
        m=self.model();q=m.query(self.Q)
        for mode in MODES:self.assertFalse(choose(q,self.X,np.zeros(self.Y.shape[1]),mode,[])["permit"])
    def test_invalid_prior_and_dose(self):
        with self.assertRaises(ValueError):same_dose(np.zeros((1,D)))
        bad=dict(self.F);bad["bilinear"]=bad["bilinear"][:-1]
        with self.assertRaises(ValueError):RankShell(self.X,self.A,self.Y[self.A],bad)
    def test_state_guard(self):
        b={"state":"base","root":"a"*64,"witness":"b"*64,"start":5,"masked_sha":"c"*64,"anchor":"d"*64,"atp":[1.]*Z,"ado":[0.]*Z}
        f,g=factors("cross");r={**b,"state":"cross","anchor":"e"*64,"atp":[f]*Z,"ado":[g]*Z}
        state_receipt(r,b,"cross")
        with self.assertRaises(ValueError):state_receipt({**r,"masked_sha":"f"*64},b,"cross")
        with self.assertRaises(ValueError):state_receipt({**r,"ado":[.01]*Z},b,"cross")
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
        self.assertEqual(row["arms"],4*24+2*(2+6+24+8+2+20))
        self.assertLess(max(i for i,k in enumerate(calls) if k.startswith("shell_anchor:")),min(i for i,k in enumerate(calls) if k.startswith("panel:")))
        self.assertLess(max(i for i,k in enumerate(calls) if k.startswith("panel:")),min(i for i,k in enumerate(calls) if k.startswith("reference:")))
        for st in row["report"].values():
            for r in st["roles"].values():
                for p in r["modes"].values():
                    self.assertTrue(p["repeat_exact"]);self.assertAlmostEqual(p["physical"]["cost"],DOSE,places=14)
        raw={"seed":seed,"source":src.record(),"conditions":row["conditions"],
             "arms":{s:{k:t.record() for k,t in aa.items()} for s,aa in arms.items()}}
        recomputed=assess(raw);self.assertEqual(recomputed["report"],row["report"])
        raw["conditions"]["cross"]["masked_sha"]="f"*64
        with self.assertRaises(ValueError):assess(raw)

if __name__=="__main__":unittest.main()
