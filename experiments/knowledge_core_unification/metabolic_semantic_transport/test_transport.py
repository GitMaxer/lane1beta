"""Synthetic contracts, never native evidence."""
import unittest
import hashlib
from transport import *
from experiment27 import evaluate,assess

class Map:
    def __init__(self,k):self.k=k
    def query(self,U):return query_rows(U)[:,:2]*self.k

class TestTransport(unittest.TestCase):
    def setUp(self):
        self.U=np.array([[.12,0,0,0],[-.12,0,0,0],[0,.12,0,0],[0,-.12,0,0]])
        self.corners=[Map(1),Map(2),Map(3),Map(4)]
        self.Y=self.U[:,:2]*2.5
        self.E=np.full((4,4),.12)
    def model(self,x=(.5,.5),E=None,Y=None):
        return Transport(x,self.corners,self.U,self.Y if Y is None else Y,self.E if E is None else E)
    def test_partition(self):
        np.testing.assert_array_equal(state_weights((0,0)),[1,0,0,0])
        np.testing.assert_array_equal(state_weights((1,1)),[0,0,0,1])
        np.testing.assert_allclose(state_weights((.75,.25)),[.1875,.5625,.0625,.1875])
        with self.assertRaises(ValueError):state_weights((1.01,.5))
    def test_equal_events_ablation(self):
        m=self.model()
        np.testing.assert_allclose(m.query(self.U,"event_transport"),m.query(self.U,"transport"),atol=1e-14)
    def test_event_weight(self):
        E=self.E.copy();E[:,0]=0;E[:,3]=.8
        m=self.model(E=E);w=m.weights(self.U)
        self.assertTrue(np.all(w[:,0]>w[:,3]));self.assertTrue(np.min(w)>0)
        np.testing.assert_allclose(w.sum(axis=1),1)
    def test_corner_support(self):
        m=self.model(x=(1,0));np.testing.assert_array_equal(m.weights(self.U),np.tile([0,1,0,0],(4,1)))
    def test_off(self):
        m=self.model()
        for k in MODES:np.testing.assert_array_equal(m.query(np.zeros((1,D)),k),np.zeros((1,2)))
    def test_sparse_correction(self):
        Y=self.U[:,:2]*6;m=self.model(Y=Y)
        self.assertLess(rms(m.query(self.U,"transport")-Y),rms(m.query(self.U,"bilinear")-Y))
    def test_anchored_psd(self):
        K=kzero(self.U,self.U)
        self.assertGreaterEqual(np.linalg.eigvalsh(K).min(),-1e-12)
        np.testing.assert_array_equal(kzero(np.zeros((1,D)),self.U),np.zeros((1,len(self.U))))
    def test_catalogue(self):
        U=catalogue();np.testing.assert_allclose(np.sum(U*U,axis=1),DOSE,rtol=0,atol=1e-14)
        self.assertEqual(len(U),len(set(map(tuple,U))))
        self.assertTrue(np.all(np.sum(abs(U),axis=1)<=BUDGET))
        np.testing.assert_array_equal(U,catalogue())
    def test_detectability(self):
        U=catalogue();Y=U[:,:2];g=Y[0];v=[{"u":U[0].tolist(),"qualified":True}]
        self.assertTrue(plan(U,Y,g,v,rms(g))["permit"])
        self.assertFalse(plan(U,Y,np.zeros(2),v,0)["permit"])
        self.assertFalse(plan(U,Y,g,[],rms(g))["permit"])
    def test_invalid_queries(self):
        m=self.model()
        for q in (np.array([[np.nan,0,0,0]]),np.ones((1,D)),np.zeros((1,3))):
            with self.assertRaises(ValueError):m.query(q,"event_transport")
        with self.assertRaises(ValueError):self.model(E=np.full((4,4),-1))
    def test_immutable_address(self):
        a=Address("a"*64,"agent",2);b=Address("a"*64,"recipient",2)
        self.assertNotEqual(a.digest,b.digest)
        self.assertNotEqual(a.digest,Address("a"*64,"agent",3).digest)
        with self.assertRaises(Exception):a.token=3
    def test_chemical_receipt(self):
        b={"state":"base","root":"a"*64,"witness":"b"*64,"start":5,"masked_sha":"c"*64,"anchor":"d"*64,"atp":[1.]*Z,"ado":[0.]*Z}
        r={**b,"state":"mid","anchor":"e"*64,"atp":[.925]*Z,"ado":[.06]*Z}
        state_receipt(r,b,"mid")
        with self.assertRaises(ValueError):state_receipt({**r,"masked_sha":"f"*64},b,"mid")
        with self.assertRaises(ValueError):state_receipt({**r,"ado":[.05]*Z},b,"mid")
    def test_weak_in_weighted_metric(self):
        self.assertAlmostEqual(weighted([{"target_rms":1.,"absolute":.5},{"target_rms":0.,"absolute":.5}]),np.sqrt(.5))
    def test_synthetic_end_to_end_and_tamper(self):
        # Mock physical plant with complete tape schema; no claim of native execution.
        from morphogenesis import Trace,DKEY
        seed=DEV[0]
        q=np.ones(W);role=np.stack([np.roll(np.arange(1,W+1,dtype=float),1),np.roll(np.arange(1,W+1,dtype=float),3)])
        src=Source(SOURCE_ID,0,SCENE,(27,3,9,2),(3,2),hashlib.sha256(SCENE.encode()).hexdigest(),q,role,np.arange(1,W+1,dtype=float))
        rng=np.random.default_rng(seed*31+src.tokens[0]);baseline=rng.uniform(.44,.56,(T,W));baseline[:4]+=.04;baseline[4:]=.50
        def prepare(s):
            f,g=factors(s)
            return {"state":s,"root":"a"*64,"witness":src.witness,"start":0,"masked_sha":"b"*64,
                    "anchor":pin(s),"atp":[f]*Z,"ado":[g]*Z}
        def run(s,k,a):
            ls={k:np.zeros((T,w)) for k,w in SHAPES.items()}
            ls["input"]=(baseline+a).astype(np.float32).astype(float);ls["source"][:]=0
            f,g=factors(s);ls["zone_atp"][:]=f;ls["zone_ado"][:]=g
            ls["mesh"][P-1,:D]=a[P-1,:D]*(f+g)
            c=prepare(s);t=Trace(seed,c["root"],c["anchor"],src.witness,c["anchor"],pin([s,a.tolist()]),tuple(range(1,T+1)),a,tuple(ls.items()))
            return ThresholdTape(t,np.zeros((T,Z,len(DKEY))))
        row,arms=evaluate(seed,src,prepare,run)
        self.assertEqual(set(row["report"]),set(INTERIOR))
        self.assertEqual(row["arms"],4*24+2*32)  # 24 corner /32 target arms
        for st in row["report"].values():
            for r in st["roles"].values():
                for p in r["modes"].values():
                    self.assertTrue(p["repeat_exact"]);self.assertAlmostEqual(p["physical"]["cost"],DOSE,places=14)
        # Reassess through serialized raw records then disallow a tampered receipt.
        raw={"seed":seed,"source":src.record(),"conditions":row["conditions"],
             "arms":{s:{k:t.record() for k,t in aa.items()} for s,aa in arms.items()}}
        recomputed=assess(raw);self.assertEqual(recomputed["report"],row["report"])
        raw["conditions"]["mid"]["masked_sha"]="f"*64
        with self.assertRaises(ValueError):assess(raw)

if __name__=="__main__":unittest.main()
