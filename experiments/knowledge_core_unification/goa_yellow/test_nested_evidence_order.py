import os
import unittest
from .benchmark_extraction import load_core
from .hkb_direct import bind_hkb_read
from .benchmark_nested_evidence_factored import fixture
from .benchmark_nested_evidence_obligations import args_for
from .nested_evidence_order import order_nested_evidence
from .nested_evidence_schedule import EvidenceTarget
from .nested_source_fused import qualify_nested_sources_once

def oracle(schedule):
    """Independent exhaustive count-vector sequence search."""
    inventory={(r.kind,r.proposition):r.observation_count for r in schedule.selected}
    routes={}; weights={}
    covered={(x.target.object,x.target.mode,x.target.head_group):x.target.utility for x in schedule.covered}
    for r in schedule.planner.routes:
        k=r.object,r.mode,r.head_group
        if k not in covered:continue
        opts=[]
        for p in r.alternatives:
            if p.requires_fit_revalidation:continue
            req={(x.kind,x.proposition):x.observation_count for x in p.requirements}
            if all(inventory.get(x,0)>=n for x,n in req.items()):opts.append(req)
        if opts:routes[k]=opts;weights[k]=covered[k]
    counts={k:0 for k in inventory}
    def recurse(area):
        best=area
        for k,lim in inventory.items():
            if counts[k]==lim:continue
            counts[k]+=1
            g=sum(weights[k] for k,opts in routes.items() if any(all(counts[x]>=n for x,n in p.items()) for p in opts))
            best=max(best,recurse(area+g));counts[k]-=1
        return best
    return recurse(0)

def verify_prefixes(c,binding,w,laws,q,r,seed,pairwise):
    actual=w;heads={};checked=stale=0
    for i,step in enumerate(r.steps):
        g=f'order-external-{seed}-{i}';p=step.proposition
        actual=actual.revise(add=(c.Fact(g,'scope',p.subject,p.predicate,p.object,g),))
        if step.kind!='independently_reobserve_premise':heads.setdefault(p.object,[]).append(g)
        kw,_=args_for(binding,actual,laws)
        got=qualify_nested_sources_once(actual,q,total_work_units=1000000,pairwise_distinct_leaves=pairwise,**kw)
        if r.schedule.requires_external_fit_revalidation:
            assert not got.complete_negative_diagnostics;stale+=1;continue
        assert got.complete_negative_diagnostics
        statuses={(x.object,x.head_group):x.status for x in got.diagnostic.candidates}
        utility=0
        for x in r.schedule.covered:
            t=x.target
            if t.mode=='existing_head_group':available=statuses.get((t.object,t.head_group))=='independent_conditional'
            else:available=any(statuses.get((t.object,g))=='independent_conditional' for g in heads.get(t.object,()))
            if available:utility+=t.utility
        assert utility==step.conditional_utility,(utility,step)
        checked+=1
    return checked,stale

class TestOrder(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path=os.environ.get('GOA_HKB_ULTIMATE_CORE')
        if not path:raise unittest.SkipTest('actual pinned HKB required')
        cls.c=load_core(path);cls.b=bind_hkb_read(cls.c.read)
    def run_case(self,kind='prefix_or',method='exact',cap=1000000,**more):
        w,l,q=fixture(self.c,93488,kind,4,kind!='revalidation')
        kw,_=args_for(self.b,w,l)
        r=order_nested_evidence(w,q,total_work_units=cap,observation_budget=6,order_method=method,
             pairwise_distinct_leaves=kind=='strict_prefix',include_revalidation=kind=='revalidation',**kw,**more)
        return w,l,q,r
    def test_exact_oracle_and_actual_prefixes(self):
        for kind in ('prefix_or','strict_prefix','shared_heads','connected_no_common','common_only','revalidation'):
            w,l,q,r=self.run_case(kind)
            self.assertTrue(r.final_current_pin_verified,r.reason);self.assertEqual(r.prefix_area,oracle(r.schedule))
            self.assertEqual(len(r.steps),r.schedule.observation_count)
            verify_prefixes(self.c,self.b,w,l,q,r,937,kind=='strict_prefix')
    def test_equal_union_and_greedy(self):
        a=self.run_case()[-1]
        for method in ('marginal','package','critical'):
            b=self.run_case(method=method)[-1]
            self.assertEqual(a.schedule.selected,b.schedule.selected);self.assertLessEqual(b.prefix_area,a.prefix_area)
            self.assertEqual(b.terminal_utility,a.terminal_utility)
    def test_missing_and_stopping(self):
        r=self.run_case(stop_utility=1,availability_scenario=(True,False,True))[-1]
        self.assertEqual(r.scenario_available_prefix,1);self.assertTrue(r.scenario_requires_replan)
        self.assertEqual(r.scenario_prefix_utility,r.steps[0].conditional_utility)
        self.assertIsNotNone(r.stop_after);self.assertGreaterEqual(r.steps[r.stop_after-1].conditional_utility,1)
        self.assertFalse(r.hkb_support_qualified or r.write_permitted or r.execution_permitted)
    def test_bounds_and_gated(self):
        r=self.run_case(max_states=1)[-1];self.assertEqual(r.status,'deferred');self.assertFalse(r.steps)
        r=self.run_case(cap=1)[-1];self.assertLessEqual(r.work_units,1)
        r=self.run_case('revalidation')[-1];self.assertTrue(r.revalidation_gated_targets);self.assertEqual(r.prefix_area,0)

if __name__=='__main__':unittest.main()
