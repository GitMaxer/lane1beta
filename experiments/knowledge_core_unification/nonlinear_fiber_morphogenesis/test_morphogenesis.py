"""Mechanics and adversarial tests. Synthetic controls are not native evidence."""
import hashlib,unittest
import numpy as np
from morphogenesis import *
from experiment26 import collect_case,assess

class Synthetic:
    def __init__(self,seed=HOLD26[0],sid="hold6",hard=False):
        self.seed=seed;self.sid=sid;self.hard=hard
        raw=SCENES26[sid][0];mapping={"alpha":1,"beta":2,"gamma":3,"delta":4,"gives":8,"shows":9}
        words=raw.split();ids=(20+int(words[0][5:]),mapping[words[1]],mapping[words[2]],mapping[words[3]])
        roles=np.zeros((2,W));roles[0,0]=1;roles[1,1]=1;verb=np.zeros(W);verb[2]=1
        self.src=Source(sid,0,raw,ids,(ids[1],ids[3]),hashlib.sha256(raw.encode()).hexdigest(),np.ones(W),roles,verb)
        rng=np.random.default_rng(seed*31+ids[0]);self.base=rng.uniform(.44,.56,(T,W))
        self.base[:GOAL_T]+=.04;self.base[GOAL_T:]=.5
    def run(self,a):
        ll={k:np.zeros((T,n)) for k,n in SHAPES.items()}
        ll["input"][:]=(self.base+a).astype(np.float32)
        ll["source"][:]=-2;ll["source"][:,:D]=np.array([0,1,0,1])
        ll["mesh"][:,:D]=.5+a[:,:D]
        ll["zone_atp"][:]=1.
        phys=np.zeros((T,Z,len(DKEY)));phys[:,:,0]=1;phys[:,:,1]=N
        if self.hard:
            for j in range(T):
                if a[j,0]>.1:
                    ll["spikes"][j,:60]=1;phys[j,0,2]=60;phys[j,0,5]=60
                    phys[j,0,6]=.6;phys[j,0,7]=-3;ll["mesh"][j,:D]+=.15
        h=pin(self.seed)
        t=Trace(self.seed,h,h,self.src.witness,h,fp(a),tuple(range(3,3+T)),a,tuple(ll.items()))
        return ThresholdTape(t,phys)

class Mechanics(unittest.TestCase):
    def setUp(self):
        self.plant=Synthetic(hard=True);self.z=self.plant.run(np.zeros((T,W)));self.p=1
        self.shared=[self.plant.run(a) for _,a in shared_actions(1)]
    def test_comparator_parity(self):
        r=self.z.record();r["physical"][0][0][5]=1;r["physical_sha"]=fp(np.array(r["physical"]))
        with self.assertRaises(ValueError):ThresholdTape.decode(r)
    def test_count_overflow(self):
        p=self.z.physical.copy();p[0,0,2]=N+1
        with self.assertRaises(ValueError):ThresholdTape(self.z.trace,p)
    def test_refractory_block_count(self):
        p=self.z.physical.copy();p[0,0,3]=1
        with self.assertRaises(ValueError):ThresholdTape(self.z.trace,p)
    def test_inactive_must_be_zero(self):
        p=self.z.physical.copy();p[0,0,0]=0
        with self.assertRaises(ValueError):ThresholdTape(self.z.trace,p)
    def test_physical_pin(self):
        r=self.z.record();r["physical"][0][0][7]=.1
        with self.assertRaises(ValueError):ThresholdTape.decode(r)
    def test_threshold_prefix(self):
        a=axis_action(2,0,1);t=self.plant.run(a);p=t.physical.copy();p[0,0,7]=.1
        with self.assertRaises(ValueError):tape_match(self.z,ThresholdTape(t.trace,p),a)
    def test_threshold_distance_even_without_new_spikes(self):
        p=self.z.physical.copy();p[0,0,7]=4;p[0,0,2]=30;p[0,0,3]=30
        t=ThresholdTape(self.z.trace,p)
        self.assertGreater(event_distance(self.z,t,1),0)
    def test_refinement_deterministic_novel_bounded(self):
        a,r=choose_refinement(self.shared,1);b,s=choose_refinement(self.shared,1)
        self.assertTrue(np.array_equal(a,b));self.assertEqual(r,s)
        self.assertLessEqual(np.abs(a).sum(),BUDGET+1e-10)
        self.assertGreaterEqual(r["novelty"],NOVEL)
    def test_refinement_changed_by_actual_event_evidence(self):
        a,r=choose_refinement(self.shared,1)
        bland=Synthetic(hard=False);plain=[bland.run(a) for _,a in shared_actions(1)]
        b,s=choose_refinement(plain,1)
        self.assertNotEqual(r["parents"],s["parents"])
    def test_equal_additional_budget(self):
        self.assertEqual(len(fixed_actions(1)),EXTRA)
        nodes=list(self.shared)
        for _ in range(EXTRA):
            a,r=choose_refinement(nodes,1);nodes.append(self.plant.run(a))
        self.assertEqual(len(nodes),len(self.shared)+EXTRA)
    def test_exact_node_prediction(self):
        m=CellAtlas(self.z,self.shared,1)
        t=self.shared[3];y,info=m.query(node_u(t,1))
        np.testing.assert_array_equal(y,effect(self.z.trace,t.trace))
        self.assertTrue(info["supported"])
    def test_event_pairwise_compatible(self):
        m=CellAtlas(self.z,self.shared,1,True)
        y,info=m.query(np.array([.15,.03,-.01,.01]))
        self.assertTrue(all(m.E[i,j]<=RADIUS for i,j in itertools.combinations(info["members"],2)))
    def test_simplex_domain(self):
        X=np.array([[0,0,0,0],[.36,0,0,0],[0,.36,0,0]])
        u=np.array([.12,.10,0,0]);w=simplex_weights(X,u)
        self.assertAlmostEqual(w.sum(),1.);self.assertTrue(np.all(w>=0))
        self.assertLess(l1(w@X,u),.03)
    def test_local_validation_abstains_outside_radius(self):
        m=CellAtlas(self.z,self.shared,1);u=np.array([.15,.03,-.01,.01]);_,meta=m.query(u)
        valid=[{"qualified":True,"u":[-.36,0,0,0],"meta":{"pivot":meta["pivot"]}}]
        self.assertFalse(local_certificate(m,meta,u,valid))
    def test_bad_validator_not_permission(self):
        m=CellAtlas(self.z,self.shared,1);u=np.array([.15,.03,-.01,.01]);_,meta=m.query(u)
        self.assertFalse(local_certificate(m,meta,u,[{"qualified":False,"u":u.tolist(),"meta":meta}]))
    def test_catalogue_novel_and_shared(self):
        a=catalogue(1,self.shared);b=catalogue(1,self.shared)
        self.assertEqual(len(a),CATALOG);np.testing.assert_array_equal(a,b)
        self.assertTrue(all(min(l1(u,node_u(t,1)) for t in self.shared)>=NOVEL for u in a))
    def test_null_reference_abstention(self):
        self.assertFalse(inverse({},np.zeros(10),"adaptive")["permit"])
    def test_shadow_owner_quorum_fault_and_tamper(self):
        def row(s):
            r={"source_id":"hold6","seed":s,"root":pin(s),"witness":"a"*64,"pair_gate":{"adaptive":True},
               "adaptive_cell_sha":"b"*64};r["receipt"]=pin(r);return r
        a,b=row(HOLD26[0]),row(HOLD26[1])
        self.assertEqual(shadow_consolidate([a]),{})
        self.assertFalse(shadow_consolidate([a,b])["hold6"]["runtime_authority"])
        old=pin([a,b])
        with self.assertRaises(RuntimeError):shadow_consolidate([a,b],fault=True)
        self.assertEqual(pin([a,b]),old);b["pair_gate"]["adaptive"]=False
        with self.assertRaises(ValueError):shadow_consolidate([a,b])

class EndToEnd(unittest.TestCase):
    def test_complete_synthetic_case(self):
        p=Synthetic(hard=True);raw=collect_case(p.seed,p.src,p.run);r=assess(raw)
        self.assertEqual(r["arms"],len(raw["arms"]))
        self.assertEqual(r["ticks"],T*r["arms"])
        self.assertEqual(r["source_id"],p.sid)
        self.assertTrue(all(v["gates"][m]["repeat_exact"] for v in r["roles"].values() for m in ("adaptive","fixed")))
        self.assertTrue(all(x["extra_per_model"]==EXTRA for x in r["phases"].values()))
        self.assertTrue(all(len(x["validation"][m])==2 for x in r["phases"].values() for m in MODES))

if __name__=="__main__":unittest.main()
