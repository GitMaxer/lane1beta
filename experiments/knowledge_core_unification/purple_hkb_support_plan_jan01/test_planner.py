import unittest
import importlib.util
import numpy as np
from ..purple_hkb_triple_route_jan01.routes import HIDDEN,all_cells,descriptor
from ..purple_hkb_deep_law_jan01.models import freeze,tt_shapes
from .planner import plan,plan_cap,plan_hybrid,arr,PARTS,witness
class Lib:
    def __init__(self):
        rng=np.random.default_rng(9987);self.s=freeze('tt',2,[rng.normal(size=s)for s in tt_shapes((4,4,4,4,4,2),2)])
    def axis(self,f):return 1
    def base(self,f):return self.s
class Planner(unittest.TestCase):
    def test_exact_capacity(self):
        r=HIDDEN[1];x=list(map(tuple,all_cells(0,r,0)));self.assertEqual(len(x),32)
        current={p:arr([])for p in PARTS}
        q=plan(None,0,0,r,0,current,x[:28],{'fit':6,'cal':12,'guard':12},3)
        self.assertEqual(q['state'],'infeasible_capacity')
    def test_joint_capacity(self):
        r=HIDDEN[0];x=list(map(tuple,all_cells(0,r,0)));axes,_=descriptor(r);k=tuple(x[0][j]for j in axes)
        same=[z for z in x if tuple(z[j]for j in axes)==k]
        current={p:arr([])for p in PARTS};pool=[z for z in x if z not in same]+same[:1]
        q=plan(None,0,0,r,0,current,pool,{'fit':6,'cal':16,'guard':16},6)
        self.assertEqual(q['state'],'infeasible_capacity');self.assertEqual(q['conflicts'],[(k,2,1)])
    @unittest.skipUnless(importlib.util.find_spec("scipy"),"optional experimental MILP dependency")
    def test_disjoint_witness(self):
        r=HIDDEN[0];x=list(map(tuple,all_cells(0,r,0)));current={p:arr([])for p in PARTS};b={'fit':6,'cal':16,'guard':16};lib=Lib()
        q=plan(lib,0,0,r,0,current,x,b,12345)
        self.assertEqual(q['state'],'feasible');self.assertEqual(sum(map(len,q['picked'].values())),38)
        self.assertEqual(len(set(z for seq in q['picked'].values() for z in seq)),38)
        self.assertTrue(witness(lib,0,0,r,0,current,q['picked'])[0])
        h=plan_hybrid(lib,0,0,r,0,current,x,b,12345);self.assertEqual(h['state'],'feasible');self.assertTrue(witness(lib,0,0,r,0,current,h['result']['picked'])[0])
        thin=[z for p in PARTS for z in q['picked'][p]];f=plan_cap(lib,0,0,r,0,current,thin,40,12345)
        self.assertEqual(f['state'],'feasible');self.assertEqual(sum(f['result']['budget'].values()),38)
        self.assertEqual(plan(lib,0,0,r,0,current,thin,{'fit':8,'cal':16,'guard':16},1)['state'],'infeasible_budget')
        with self.assertRaises(AssertionError):plan(lib,0,0,r,0,{**current,'fit':arr([x[0]])},x,b,1)
    def test_bad_scope_design(self):
        r=HIDDEN[0];x=list(map(tuple,all_cells(0,r,0)));lib=Lib();lib.s=freeze('tt',2,[np.ones(s)for s in tt_shapes((4,4,4,4,4,2),2)])
        q=plan(lib,0,0,r,0,{p:arr([])for p in PARTS},x,{'fit':6,'cal':16,'guard':16},1)
        self.assertEqual(q['state'],'scope_design_not_certifiable')
if __name__=='__main__':unittest.main()
