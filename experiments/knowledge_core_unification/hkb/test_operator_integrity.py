import unittest
from dataclasses import replace
import numpy as np
from experiments.knowledge_core_unification.hkb.body import _receipt
from experiments.knowledge_core_unification.hkb.bound_world import HOME,PATHS,calibration,world
from experiments.knowledge_core_unification.hkb.contract import Query
from experiments.knowledge_core_unification.hkb.readplan import ReadPlan
from experiments.knowledge_core_unification.hkb.superposition import Memory,address
from experiments.knowledge_core_unification.hkb.trajectory import freeze,travel,trajectory_current

class OperatorIntegrity(unittest.TestCase):
    def test_program_owner_epoch_and_law_binding(self):
        cal,_,_=calibration(9421);p=freeze(cal,HOME,("a","b"))
        foreign,_,_=calibration(9422);other=freeze(foreign,HOME,("a","b"))
        w=world(9421,4);m=Memory.acquire(w.body,("sense",),seed=9421)
        q=w.queries["held-0"];path=PATHS[0];a=travel(m,p,q,path);b=travel(m,other,q,path)
        self.assertEqual(p.epoch,other.epoch);self.assertNotEqual(p.digest,other.digest)
        self.assertEqual((a.status,b.status),("inferred","inferred"))
        self.assertNotEqual(a.inferred,b.inferred);self.assertTrue(trajectory_current(m,p,a))
        for r in (replace(p,calibration=foreign),replace(p,laws=other.laws)):
            t=travel(m,r,q,path)
            self.assertFalse(r.current());self.assertFalse(trajectory_current(m,r,a))
            self.assertEqual(t.status,"stale");self.assertEqual(t.facts,a.facts);self.assertFalse(t.inferred)
        cal.revoke(_receipt(next(iter(cal._active.values()))[0]))
        self.assertFalse(p.current())
        r=replace(p,epoch=cal._atlas.epoch)
        self.assertFalse(r.current());self.assertEqual(travel(m,r,q,path).status,"stale")

    def test_inverse_plan_cannot_change_memory_content(self):
        cal,_,_=calibration(9421);p=freeze(cal,HOME,("a","b"))
        w=world(9421,4);m=Memory.acquire(w.body,("sense",),seed=9421)
        q=w.queries["held-1"];key=address(Query.parse(q));plan=ReadPlan.compile(m,key);path=PATHS[0]
        r=travel(m,p,q,path,plan=plan)
        self.assertTrue(plan.content_current());self.assertEqual(r.status,"inferred")
        dual=np.frombuffer(plan.dual,"<f8").reshape(-1,m.width).copy();dual[:3]=dual[:3][::-1]
        for alt in (replace(plan,dual=dual.astype("<f8").tobytes()),replace(plan,dual=plan.dual[:-8]),ReadPlan(plan.key,plan.layout,plan.dual),replace(plan,dual=bytearray(plan.dual))):
            self.assertFalse(alt.content_current());self.assertEqual(alt.recover(m,key),("interference",None))
            t=travel(m,p,q,path,plan=alt)
            self.assertEqual(t.status,"interference");self.assertFalse(t.inferred);self.assertEqual(t.facts,r.facts)
            self.assertEqual((t.memory,t.theta),(r.memory,r.theta))
