import unittest
from dataclasses import replace
import numpy as np
from .budget_pages import BudgetMemory,_allocate,_geometry,_bucket
from .fast_budget_pages import FastBudgetMemory,LayoutCache,_GramPrefix,allocate_fast,_slot_cost
from .superposition import Slot
from .bound_world import world,record,HOME
from .hybrid_benchmark import key,flat,assess
from .budget_pages_benchmark import make


def layout(plan):return [(tuple(s.key for s in c.slots),c.width,c.mode,c.cost,c.work) for c in plan]


class FastPlannerTests(unittest.TestCase):
    def test_candidate_agreement_and_cache_proof_independence(self):
        seed=20301;rng=np.random.default_rng(seed);cache=LayoutCache('test',seed)
        checked=0
        for width in (256,512):
            for repeated in (False,True):
                slots=tuple(Slot(('lab','ctx',7,'sense','agent',f'a{i}','patient'),sum(1<<int(j) for j in (np.arange(12) if repeated else rng.choice(64,(i%7)+1,replace=False))),'0'*64) for i in range(24))
                for start in range(0,len(slots),3):
                    gram=_GramPrefix(cache,width);n=0
                    for end in range(start+1,len(slots)+1):
                        n+=slots[end-1].mask.bit_count()
                        if 4*n>width:break
                        segment=slots[start:end];sig=tuple((s.key,s.mask) for s in segment)
                        for mode in ('bound','hybrid'):
                            ref=_geometry(sig,seed,width,mode);fast=cache.condition((width,mode,sig),lambda:gram.test(segment,mode))
                            self.assertEqual(ref is None,fast is None);checked+=1
        self.assertGreater(checked,200)
        prior=cache.stats['decision_hits'];cache.condition((width,mode,sig),lambda:self.fail('same geometry recomputed'))
        self.assertEqual(cache.stats['decision_hits'],prior+1)

    def test_exact_pareto_choices_and_budget_refusal(self):
        rng=np.random.default_rng(20311);slots=[]
        for i in range(18):
            mask=sum(1<<int(j) for j in rng.choice(64,[1,3,5,8,11,16][i%6],replace=False))
            slots.append(Slot(('lab' if i<9 else 'archive',f'ctx{i%3}',7,'sense','agent',f'a{i}','patient'),mask,'0'*64))
        groups={}
        for s in slots:groups.setdefault(_bucket(s),[]).append(s)
        cache=LayoutCache('test',20311)
        for budget in (10000,16000,22000):
            for objective in ('latency','memory'):
                try:ref=_allocate(groups,20311,budget,objective)
                except ValueError:
                    with self.assertRaises(ValueError):allocate_fast(groups,20311,budget,objective,cache)
                    continue
                fast=allocate_fast(groups,20311,budget,objective,cache)
                self.assertEqual(layout(ref),layout(fast))
        self.assertGreater(cache.stats['byte_prunes'],0)
        self.assertGreater(cache.stats['decision_hits'],0)
        full=LayoutCache('test',20311,digest_keys=False)
        self.assertEqual(layout(allocate_fast(groups,20311,22000,cache=cache)),layout(allocate_fast(groups,20311,22000,cache=full)))
        self.assertLess(cache.decision_bytes,full.decision_bytes)

    def test_actual_byte_generation_and_revisions(self):
        b,states,places,receipts=make(20321,'sparse_skew')
        cap=16000;old=BudgetMemory.acquire(b,('sense',),budget=cap,seed=20321)
        new=FastBudgetMemory.acquire(b,('sense',),budget=cap,seed=20321)
        self.assertEqual(old.generation,new.generation)
        self.assertEqual([p.signal for p in old.blocks],[p.signal for p in new.blocks])
        self.assertTrue(new.content_current())
        who='datum-02';state={j:(p[1],p[2],p[0]) for j,p in states[who].items()}
        record(b,'obs-'+who,who,state,revision=1,place=places[who])
        self.assertEqual(new.recover(key(who,places[who]))[0],'stale')
        miss=new.planning_accounting()['decision_misses'];old=old.refresh();new=new.refresh()
        self.assertEqual(old.generation,new.generation);self.assertEqual(new.planning_accounting()['decision_misses'],miss)
        for receipt in receipts['datum-03']:b.revoke(receipt)
        old=old.refresh();new=new.refresh();self.assertEqual(old.generation,new.generation)
        keys=[key(w,places[w]) for w in states];r=assess(new,flat(b,keys),keys);self.assertEqual((r['correct'],r['negative_correct'],r['wrong']),(27,1,0))

    def test_cache_limits_and_seed_invalidation(self):
        cache=LayoutCache('test',20327,column_budget=40000,decision_budget=120)
        slots=tuple(Slot(('lab','ctx',7,'sense','agent',f'a{i}','patient'),15,'0'*64) for i in range(8))
        p=_GramPrefix(cache,256)
        for i in range(1,len(slots)+1):
            s=slots[:i];sig=tuple((x.key,x.mask) for x in s);cache.condition((256,'bound',sig),lambda:p.test(s,'bound'))
        a=cache.accounting();self.assertLessEqual(a['column_bytes'],40000);self.assertLessEqual(a['decision_bytes'],120)
        self.assertGreater(a.get('column_evictions',0),0);self.assertGreater(a.get('decision_evictions',0),0)
        with self.assertRaisesRegex(ValueError,'foreign seed'):allocate_fast({_bucket(slots[0]):slots},20329,20000,cache=cache)

if __name__=='__main__':unittest.main()
