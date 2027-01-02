"""Incremental delta adapter, transactional hybrid heap, actual demand tests."""
import os
import unittest
from dataclasses import dataclass
from pathlib import Path
from random import Random

try:
    from .priority_agenda import SmallHeapAgenda,AgendaExhausted,SlotPriority
    from .demand_agenda import DemandAgendaSelector
    from . import benchmark_demand_agenda as b
except ImportError:
    from priority_agenda import SmallHeapAgenda,AgendaExhausted,SlotPriority
    from demand_agenda import DemandAgendaSelector
    import benchmark_demand_agenda as b


@dataclass(frozen=True)
class Delta:
    kind:str
    key:tuple
    phase:str="body"
    waiting_count:int=1
    min_remaining_hops:int=1
    max_depth:int=1


class FakeDemand:
    def __init__(self):self.current={};self.events=[]
    def up(self,key,count=1,remaining=1,depth=1,phase="body"):
        d=Delta("upsert",key,phase,count,remaining,depth)
        self.current[key]=d;self.events.append(d)
    def close(self,key):
        d=self.current.pop(key)
        self.events.append(Delta("remove",key,d.phase,d.waiting_count,d.min_remaining_hops,d.max_depth))
    def drain_pending_deltas(self):
        out=tuple(self.events);self.events.clear();return out
    def is_pending(self,key):return key in self.current
    def pending_priority(self,key):return self.current.get(key)
    def pending_features(self):raise AssertionError("full pending scan forbidden")


class Meter:
    def __init__(self):self.work=0;self.cap=10**9
    def charge(self,kind,n):
        if self.work+n>self.cap:return False
        self.work+=n;return True


class AdapterTests(unittest.TestCase):
    def selector(self,kind="heap",policy="structural"):
        read=[]
        s=DemandAgendaSelector(kind,policy,lambda p:read.append(p)or True)
        return s,read

    def test_exact_delta_priority_and_role_cache(self):
        for kind in("heap","small_heap","scan","linear"):
            s,reads=self.selector(kind);e=FakeDemand()
            e.up(("a","r"),1);e.up(("b","r"),3);e.up(("c","q"),2)
            out=s(e,None,1000,1)
            self.assertEqual(out.targets,(("b","r"),))
            e.close(("b","r"));e.up(("a","r"),4)
            out=s(e,None,1000,1)
            self.assertEqual(out.targets,(("a","r"),))
            e.close(("a","r"))
            out=s(e,None,1000,1)
            self.assertEqual(out.targets,(("c","q"),))
            self.assertEqual(sorted(reads),["q","r"])
            self.assertEqual(s.agenda.stats.stale_pops,0)

    def test_failed_single_not_repeated_and_cross_query_rejected(self):
        s,_=self.selector();e=FakeDemand();e.up(("a","r"),3);e.up(("b","r"),1)
        self.assertEqual(s(e,None,1000,1).targets,(("a","r"),))
        # a remains unresolved; no new HKB row preview or hidden size test.
        self.assertEqual(s(e,None,1000,1).targets,(("b","r"),))
        self.assertEqual(s(e,None,1000,1).targets,())
        with self.assertRaises(ValueError):s(FakeDemand(),None,1000,1)

    def test_prospective_selection_and_membership_reserve(self):
        s,_=self.selector();e=FakeDemand();e.up(("a","r"),1)
        out=s(e,None,1,1)
        self.assertEqual(out.targets,())
        self.assertLessEqual(out.work,1)
        s,_=self.selector();e=FakeDemand();e.up(("a","r"),1)
        out=s(e,None,100,1)
        self.assertLessEqual(out.work+len(out.targets),100)

    def test_hybrid_promotion_cutoff_atomic(self):
        def make():
            m=Meter();a=SmallHeapAgenda("structural",m.charge,threshold=2)
            for i in range(2):a.upsert(SlotPriority((str(i),"r"),False,True,3,0,1))
            return m,a
        new=SlotPriority(("new","r"),True,True,1,-1,1)
        m,a=make();prior=m.work;a.upsert(new);cost=m.work-prior;success=a.debug_snapshot()
        for extra in range(cost):
            m,a=make();before=a.debug_snapshot();m.cap=m.work+extra
            with self.assertRaises(AgendaExhausted):a.upsert(new)
            self.assertEqual(a.debug_snapshot(),before);self.assertTrue(a.debug_validate())
            self.assertLessEqual(m.work,m.cap)
        m,a=make();m.cap=m.work+cost;a.upsert(new)
        self.assertEqual(a.debug_snapshot(),success);self.assertEqual(a.promotions,1)

    def test_hybrid_randomized_exact_parity(self):
        for policy in("structural","depth","breadth"):
            rng=Random(87);m=Meter();a=SmallHeapAgenda(policy,m.charge);rows={}
            for _ in range(1000):
                k=(str(rng.randrange(24)),"r")
                if rng.random()<.7:
                    r=a.add_consumer(k,guard=False,functional=True,remaining_hops=rng.randrange(1,5),depth=rng.randrange(4));rows[k]=r
                else:
                    expected=min(rows.values(),key=lambda x:x.priority(policy),default=None)
                    got=a.pop();self.assertEqual(got,expected)
                    if got:del rows[got.key]
                self.assertTrue(a.debug_validate())
                self.assertEqual(m.work,a.stats.work_units)


CORE=os.environ.get("GOA_HKB_CORE_PATH","")


@unittest.skipUnless(CORE and Path(CORE).is_file(),"pinned HKB U15 source not supplied")
class ActualDemandTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.h=b.f.load_actual(CORE);cls.binding=b.hkb_direct.bind_hkb_read(cls.h.read)

    def test_actual_runner_arms_caps_and_final_proof(self):
        from dataclasses import replace
        for family in("wide_reconvergence","guard_conflict_mix","heterogeneous_fanout"):
            for cap in(256,512,1024,2048):
                c=replace(b.f.make_case(self.h,128001,1,family),cap=cap)
                for name in b.ARM:
                    r=b.evaluate(c,self.binding,name)
                    self.assertLessEqual(r["work"],cap)
                    self.assertFalse(r["unsafe"])
                    self.assertLessEqual(r["proof_evaluations"],1)
                    self.assertEqual(r["selection_work"],r["agenda_work"]+r["membership_work"])

    def test_full_fresh_panel_work_and_cap_contract(self):
        r=b.run(self.h)
        self.assertEqual(r["protocol"]["held_queries"],72)
        for split in("CAL","held"):
            for name,v in r[split].items():
                self.assertEqual(v["unsafe"],0)
                self.assertEqual(v["cap_violations"],0)
                self.assertEqual(v["work"],sum(v[k]for k in("type_work","seed_work","issue_work","demand_work","selection_work","reserve_work","extension_work","proof_work","final_work")))
                if name!="exact_path":
                    self.assertEqual(v["selection_work"],v["agenda_work"]+v["membership_work"])
                    self.assertEqual(v["agenda_work"],sum(v["selector_by_kind"].values()))


if __name__=="__main__":
    unittest.main()
