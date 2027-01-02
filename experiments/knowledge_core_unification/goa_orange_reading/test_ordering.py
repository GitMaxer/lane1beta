import unittest,itertools
from dataclasses import replace
import numpy as np
from .ordering import OrderedConjunctiveSession,_CaseProfile,_conditional_greedy,predict_cost
from .conjunction import ReadClause
from .conjunction_fixtures import combination_bank,full_clauses
from .fixtures import activation
from ziwago.memory.native_knowledge_core import Event


def cases(bank,codes,keys):
    out=[]
    for i,j,h in keys:
        q=(codes[i,0,0],codes[0,j,0],codes[0,0,h]);clauses=[]
        for k,c in enumerate(q):
            a=bank.plan(c,[1.]*bank.zones,[.1*k]*bank.zones,[.5]*4,bank.zones,adaptive=False)
            clauses.append(ReadClause(c,a,active=(k,),threshold=.2))
        out.append(tuple(clauses))
    return out


class OrderingTests(unittest.TestCase):
    def test_exact_CAL_cost_predictions_group_balanced_all_permutations(self):
        b,codes,_=combination_bank(n=4,zones=4);s=OrderedConjunctiveSession(b);before=b.fingerprint()
        cal=cases(b,codes,[(0,1,2),(1,2,0),(2,0,1),(3,2,1),(1,0,3),(2,1,3)]);groups=('a','a','a','b','c','c')
        policy=s.fit_order_policy(cal,groups);self.assertEqual(policy.stats.groups,3);self.assertEqual(policy.stats.full_reads,18);self.assertEqual(len(policy.estimates),6)
        weights=[1/(3*groups.count(g)) for g in groups]
        for order,estimate in policy.estimates:
            vals=[]
            for row in cal:
                r=s.read_conjunction(tuple(row[i] for i in order));self.assertTrue(r.complete)
                vals.append((r.counts.payload_bytes_read,r.counts.source_fingerprint_bytes,sum(h.evidence[0].page.payload.nbytes for h in r.candidates),r.counts.metadata_pages))
            observed=[sum(w*x[i] for w,x in zip(weights,vals)) for i in range(4)]
            np.testing.assert_allclose(observed,[estimate.score_bytes,estimate.source_digest_bytes,estimate.qualification_hash_bytes,estimate.metadata_pages],atol=1e-10,rtol=0)
        self.assertEqual(policy.estimate(policy.order('exhaustive-score')).score_bytes,min(x.score_bytes for _,x in policy.estimates))
        self.assertEqual(policy.estimate(policy.order('exhaustive-total')).total_bytes,min(x.total_bytes for _,x in policy.estimates))
        held=cases(b,codes,[(3,3,3),(0,0,0)])[0];truth=s.intersection(*full_clauses(s,held))
        for m,_ in policy.method_orders:
            ordered=s.ordered_clauses(policy,held,method=m,held_group='held');r=s.read_conjunction(ordered)
            self.assertEqual(r.confirmed_sources,truth.sources);self.assertTrue(r.complete);s.qualify_conjunction(r,clauses=ordered)
        self.assertEqual(before,b.fingerprint())

    def test_greedy_condition_redundant_clause_deferred(self):
        # Equal per-role cost. Clauses 0 and 1 return identical source sets;
        # marginal order 0,1,2 wastes a read before reducing the prefix.
        p=_CaseProfile((0b00001111,0b00001111,0b11110001),(255,255,255),(96,96,96),(768,768,768),(4096,4096,5120),255,1024,'g')
        g=_conditional_greedy([p],[1.],3,'score');self.assertEqual(g,(0,2,1))
        self.assertLess(predict_cost(p,g).score_bytes,predict_cost(p,(0,1,2)).score_bytes)
        self.assertEqual(predict_cost(p,g).qualification_hash_bytes,1024.)

    def test_policy_guard_groups_contract_budget_and_revision(self):
        b,codes,_=combination_bank();s=OrderedConjunctiveSession(b);cal=cases(b,codes,[(0,1,2),(1,2,0),(2,0,1)])
        with self.assertRaises(ValueError):s.fit_order_policy(cal,['a','a','b'])
        with self.assertRaises(MemoryError):s.fit_order_policy(cal,['a','b','c'],max_mask_bytes=1)
        with self.assertRaises(ValueError):s.fit_order_policy([(replace(x[0],active=(0,1)),*x[1:]) for x in cal],['a','b','c'])
        p=s.fit_order_policy(cal,['a','b','c']);held=cal[0]
        with self.assertRaises(ValueError):s.ordered_clauses(p,held,held_group='a')
        with self.assertRaises(ValueError):s.ordered_clauses(p,(replace(held[0],threshold=.3),*held[1:]))
        with self.assertRaises(ValueError):s.ordered_clauses(p,(replace(held[0],limit=1),*held[1:]))
        with self.assertRaises(ValueError):s.ordered_clauses(p,(replace(held[0],zones=held[0].activation.zones[:1]),*held[1:]))
        with self.assertRaises(ValueError):s.ordered_clauses(replace(p),held)
        with self.assertRaises(ValueError):OrderedConjunctiveSession(b).ordered_clauses(p,held)
        c=held[0].code;a=held[0].activation;z=a.zones[0];self.assertTrue(b.learn(a,Event(c.fingerprint,200,z,1,1,.95,True)))
        with self.assertRaises(ValueError):s.ordered_clauses(p,held)

    def test_bounded_exhaustive_only_small_clause_count(self):
        b,codes,_=combination_bank();s=OrderedConjunctiveSession(b);cal=cases(b,codes,[(0,1,2),(1,2,0),(2,0,1)])
        five=[x+(x[0],x[1]) for x in cal];p=s.fit_order_policy(five,['a','b','c'])
        self.assertNotIn('exhaustive-score',dict(p.method_orders));self.assertLessEqual(len(p.estimates),7)
        with self.assertRaises(ValueError):p.order('exhaustive-total')
        r=s.read_ordered(p,five[0],method='greedy-score',held_group='held');truth=s.intersection(*full_clauses(s,five[0]))
        self.assertEqual(r.confirmed_sources,truth.sources)

if __name__=='__main__':unittest.main()
