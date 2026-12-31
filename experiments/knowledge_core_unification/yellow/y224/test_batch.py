import unittest
from dataclasses import replace
from unittest.mock import patch
from experiments.knowledge_core_unification.hkb.bound_world import world, record
from experiments.knowledge_core_unification.hkb.contract import Query
from experiments.knowledge_core_unification.hkb.superposition import Memory, Page, address, values
from experiments.knowledge_core_unification.hkb.body import KnowledgeBody
from .batch import recover_many, MAX_BATCH
import numpy as np


def keys(w):
    return tuple(address(Query.parse(q)) for q in w.queries.values())


def missing(k):
    return (*k[:5], 'not-in-memory', k[6])


class BatchTests(unittest.TestCase):
    def setUp(self):
        self.w = world(9743, 24)
        self.m = Memory.acquire(self.w.body, ('sense',), seed=9743)
        self.keys = keys(self.w)
        self.assertGreater(len(self.m.pages), 1)

    def test_exact_fresh_and_duplicates(self):
        for width in (256, 512):
            m = Memory.acquire(self.w.body, ('sense',), width=width, seed=9743)
            q = self.keys[::-1] + self.keys[:4]*3 + (missing(self.keys[0]),)*2
            b = recover_many(m,q)
            self.assertEqual(b.rows, tuple(m.recover(k) for k in q))
            self.assertEqual(b.integrity_checks,1)
            self.assertLessEqual(b.decoded_pages, len(m.pages))
            # Independent source expectations: actual observed four soft/pure facets.
            for k,(status,field) in zip(q,b.rows,strict=True):
                if k[5]=='not-in-memory':
                    self.assertEqual(status,'missing');continue
                self.assertEqual(status,'recovered')
                self.assertEqual({i for i,_,_ in field.rows},set(self.w.states[k[5]]))
                for i,lv,p in field.rows:
                    self.assertEqual(lv,(i*7+1)%64)
                    np.testing.assert_allclose(p,self.w.states[k[5]][i],atol=1e-10)

    def test_non_target_corruption_and_stale(self):
        k=self.m.pages[0].slots[0].key
        last=self.m.pages[-1]
        corrupt=Page(last.slots, bytes(len(last.signal)))
        bad=replace(self.m,pages=self.m.pages[:-1]+(corrupt,))
        self.assertEqual(recover_many(bad,(k,)).rows,(('interference',None),))
        self.assertEqual(recover_many(bad,(k,)).decoded_pages,0)
        self.w.body.revoke(self.w.receipts['held-0'][0])
        self.assertEqual(recover_many(self.m,(k,)).rows,(('stale',None),))
        new=self.m.refresh();q=self.keys+(missing(k),)
        self.assertEqual(recover_many(new,q).rows,tuple(new.recover(a) for a in q))
        restored=Memory.acquire(KnowledgeBody.restore(self.w.body.snapshot()),('sense',),seed=self.m.seed)
        self.assertEqual(restored.generation,new.generation)
        self.assertEqual(recover_many(restored,q).rows,recover_many(new,q).rows)

    def test_mid_read_epoch_change_refuses_whole_batch(self):
        original=Page.unbind
        w=self.w;done=False
        def intervene(p,seed):
            nonlocal done
            r=original(p,seed)
            if not done:
                done=True
                w.body.revoke(w.receipts['held-0'][0])
            return r
        with patch.object(Page,'unbind',intervene):
            b=recover_many(self.m,self.keys)
        self.assertEqual(b.rows,(('stale',None),)*len(self.keys))
        self.assertGreater(b.decoded_pages,0)

    def test_revisions_conflict_and_recovery(self):
        key=next(k for k in self.keys if k[5]=='held-0')
        replacement=self.w.states['held-1'];original=self.m
        from experiments.knowledge_core_unification.hkb.bound_world import report
        for i,g in enumerate(('red','blue')):
            self.w.body.write(report('obs-held-0',g,'held-0',replacement,1), expected_prior=0)
            self.assertEqual(recover_many(original,(key,)).rows,(('stale',None),))
            new=original.refresh(); self.assertEqual(recover_many(new,self.keys).rows,tuple(new.recover(k) for k in self.keys))
            original=new
        status, f=recover_many(new,(key,)).rows[0];self.assertEqual(status,'recovered')
        for label,_,p in f.rows:np.testing.assert_allclose(p,replacement[label],atol=1e-10)

    def test_bounds_and_empty(self):
        self.assertEqual(recover_many(self.m,()).rows,())
        self.assertEqual(recover_many(self.m,()).integrity_checks,0)
        with self.assertRaises(ValueError): recover_many(self.m,(self.keys[0],)*(MAX_BATCH+1))
        with self.assertRaises(ValueError): recover_many(self.m,('bad',))

if __name__=='__main__':unittest.main()
