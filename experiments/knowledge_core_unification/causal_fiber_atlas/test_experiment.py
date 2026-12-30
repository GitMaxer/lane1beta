"""One engineered mathematical positive/negative control of the full case pipeline.
This does not execute native Flat and must never be reported as native evidence.
"""
import hashlib,unittest
import numpy as np
from fiber import *
from experiment import SCENES,cases,assess
from audit import source_baseline
from compression import storage_diagnostic,consolidated_cells

class LinearControl:
    def __init__(self,seed=HOLD[0]):
        self.seed=seed
        raw=SCENES["hold0"][0];ids=(22,3,8,4)
        roles=np.zeros((2,W));roles[0,0]=1;roles[1,1]=1;verb=np.zeros(W);verb[2]=1
        self.src=Source("hold0",0,raw,ids,(3,4),hashlib.sha256(raw.encode()).hexdigest(),np.ones(W),roles,verb)
        rng=np.random.default_rng(seed*31+22);self.base=rng.uniform(.44,.56,(T,W))
        self.base[:GOAL_T]+=.04;self.base[GOAL_T:]=.5
    def run(self,a):
        ll={k:np.zeros((T,n)) for k,n in SHAPES.items()}
        ll["input"][:]=(self.base+a).astype(np.float32)
        ll["source"][:]=-2;ll["source"][:,:D]=np.array([0,1,0,1])
        ll["mesh"][:,:D]=.5+a[:,:D]
        ll["zone_atp"][:]=1.
        h=pin(self.seed)
        return Trace(self.seed,h,h,self.src.witness,h,fp(a),tuple(range(3,3+T)),a,tuple(ll.items()))
class CaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        p=LinearControl()
        cls.raw=cases(HOLD[0],p.src,p.run)
        cls.row=assess(cls.raw)
    def test_linear_positive(self):
        self.assertTrue(self.row["pair_gate"])
        self.assertTrue(all(r["gate"] for r in self.row["roles"].values()))
        self.assertEqual(self.row["arms"],41)
        self.assertTrue(source_baseline(self.raw))
    def test_compressed_case(self):
        s=storage_diagnostic({"cases":[self.raw]},{"rows":[self.row]})
        self.assertEqual(len(s["results"]),3)
        self.assertEqual(sum(r["model_permit_retained"] for c in s["results"] for r in c["tests"]),2)
    def test_shadow_positive_two_independent_control_owners(self):
        p=LinearControl(HOLD[1])
        other=cases(HOLD[1],p.src,p.run);r=assess(other)
        ledger=ShadowLedger();self.assertTrue(ledger.admit(p.src,[self.row,r]))
        primary={"rows":[self.row,r],"ledger":{"hold0":{"admitted":True,"shadow":ledger.lookup(p.src.witness)}}}
        storage=storage_diagnostic({"cases":[self.raw,other]},primary)
        result=consolidated_cells(primary,storage)
        self.assertEqual(len(result["cells"]),2);self.assertFalse(result["runtime_authority"])
        # Invalid compression certificate reduces compact evidence below independent-owner quorum.
        next(t for c in storage["results"] if c["seed"]==HOLD[1] for t in c["tests"])["model_permit_retained"]=False
        self.assertEqual(len(consolidated_cells(primary,storage)["cells"]),0)
    def test_source_geometry_tamper(self):
        raw={**self.raw,"source":dict(self.raw["source"])}
        raw["source"]["q"]=[1.0,2.0]+[1.0]*(W-2)
        with self.assertRaises(ValueError):source_baseline(raw)
if __name__=="__main__":unittest.main()
