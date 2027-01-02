"""Actual HKB demand runner: one proof, final authority and optional agenda."""
import os
import unittest

from .benchmark_extraction import load_core
from .benchmark_path_extraction import make_fixture,BASE,oracle_class,proof_class
from .hkb_direct import bind_hkb_read
from .demand_read import DemandSelection,demand_read_hkb


class ActualDemandReadTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path=os.environ.get("GOA_HKB_ULTIMATE_CORE")
        if not path:
            raise unittest.SkipTest("set GOA_HKB_ULTIMATE_CORE to pinned a262b357b/hkb/core.py")
        cls.core=load_core(path);cls.binding=bind_hkb_read(cls.core.read)

    def test_actual_oracle_one_proof_and_cap_sweep(self):
        for kind in ("heterogeneous","branching","shared_prefix","body_conflict",
                     "missing","guard_inactive","guard_conflict","head_conflict"):
            w,ls,q,p=make_fixture(self.core,kind,49502)
            expected=oracle_class(self.core.read(w,ls,"ctx",q.subject,budget=4096))
            before=w.dump()
            for mode in ("lease","ordinary"):
                full=demand_read_hkb(self.binding,w,q,ls,owner=p.owner,context=p.context,
                                     budget=10000,shape=BASE,mode=mode)
                self.assertEqual(proof_class(full.result),expected,(kind,mode,full.stop))
                self.assertEqual(full.proof_evaluations,1)
                self.assertTrue(full.final_verified and (full.demand_closed or full.demand_conflict))
                for cap in (0,16,32,64,128,256,512):
                    r=demand_read_hkb(self.binding,w,q,ls,owner=p.owner,context=p.context,
                                      budget=cap,shape=BASE,mode=mode)
                    self.assertLessEqual(r.work_units,cap)
                    self.assertLessEqual(r.proof_evaluations,1)
                    got=proof_class(r.result)
                    self.assertTrue(got[0]=="unresolved" or got==expected,(kind,mode,cap,got))
                    if got[0]!="unresolved":
                        self.assertTrue(r.final_verified and (r.demand_closed or r.demand_conflict))
                self.assertEqual(before,w.dump())

    def test_delta_selector_no_full_snapshot_and_single_slot(self):
        w,ls,q,p=make_fixture(self.core,"shared_prefix",49503)
        expected=oracle_class(self.core.read(w,ls,"ctx",q.subject,budget=4096))
        class SimpleAgenda:
            def __init__(self):
                self.entries={};self.selected=()
            def __call__(self,engine,step,cap,batch):
                assert step.pending==()
                work=0
                for d in engine.drain_pending_deltas():
                    if work>=cap:return DemandSelection((),work,"agenda_budget")
                    work+=1
                    if d.kind=="remove":self.entries.pop(d.key,None)
                    else:self.entries[d.key]=d
                for key in self.selected:
                    if work>=cap:return DemandSelection((),work,"agenda_budget")
                    work+=1
                    d=engine.pending_priority(key)
                    if d is not None:self.entries[key]=d
                if not self.entries or work>=cap:
                    return DemandSelection((),work,"no_agenda_slot")
                key=next(iter(self.entries))
                self.entries.pop(key);work+=1
                self.selected=(key,)
                return DemandSelection((key,),work)
        r=demand_read_hkb(self.binding,w,q,ls,owner=p.owner,context=p.context,
                          budget=10000,shape=BASE,mode="lease",selector=SimpleAgenda(),
                          batch_limit=1,max_rounds=64)
        self.assertEqual(proof_class(r.result),expected,r.stop)
        self.assertTrue(r.final_verified)
        self.assertEqual(r.proof_evaluations,1)
        self.assertGreater(r.selection_work,0)


if __name__=="__main__":
    unittest.main()
