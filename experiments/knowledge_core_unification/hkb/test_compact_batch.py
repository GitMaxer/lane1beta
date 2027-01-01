import unittest
from dataclasses import replace
from unittest.mock import patch
import numpy as np
from .compact_batch import *
from .compact_batch_benchmark import make,source_truth,check
from .bound_world import report
from .hybrid_benchmark import key

class CompactBatchTests(unittest.TestCase):
    def setUp(self):
        self.body,self.states,self.places,self.receipts=make(21401,18,'mixed');self.tracker=SourceTracker(self.body)
        self.ids=list(self.states);self.keys=tuple(key(w,self.places[w])for w in self.ids)
        self.memory=CompactGeneration.acquire(self.tracker,('sense',),21401,200000,300000)
    def test_grouped_and_cache_same_source_and_no_content(self):
        truth=source_truth(self.body,self.keys);keys=self.keys[:8]+self.keys[:8]
        cache=FactorCache(8<<20)
        for group,c in ((True,None),(False,None),(True,cache),(True,cache)):
            self.assertEqual(check(keys,self.memory.read_batch(keys,c,group),truth),(16,0))
        self.assertGreater(cache.stats['hits'],0)
        for entry in cache.entries.values():
            self.assertEqual(len(entry),4);self.assertIsInstance(entry[1],bytes);self.assertIsInstance(entry[2],bytes)
        # Repeated geometry-only decode does not acquire source truth.
        with patch('experiments.knowledge_core_unification.hkb.compact_batch.factual',side_effect=AssertionError('source during geometry')):
            self.assertIsNotNone(factor_decode(self.memory.pages[0],cache))
    def test_tracked_revision_and_revoke_matches_full_scan(self):
        w=self.ids[1];state={j:(p[1],p[2],p[0])for j,p in self.states[w].items()}
        for g in ('red','blue'):self.tracker.write(report('obs-'+w,g,w,state,revision=1,place=self.places[w]),expected_prior=0)
        self.assertTrue(all(x[0]=='stale'for x in self.memory.read_batch(self.keys)))
        new=self.memory.refresh();truth=source_truth(self.body,self.keys)
        check(self.keys,new.read_batch(self.keys),truth)
        self.assertLess(new._stats['scanned'],len(self.body._postings));self.assertGreater(new._stats['reused'],0)
        for r in self.receipts[self.ids[9]]:self.tracker.revoke(r)
        later=new.refresh();truth=source_truth(self.body,self.keys)
        check(self.keys,later.read_batch(self.keys),truth)
        full=CompactGeneration.acquire(self.tracker,('sense',),21401,200000,300000)
        self.assertEqual(set(later._index),set(full._index))
        check(self.keys,full.read_batch(self.keys),truth)
    def test_tracked_chart_journal_tamper_fails_closed(self):
        w=self.ids[1];state=self.states[w]
        self.tracker.write(report('obs-'+w,'red',w,state,revision=1,place=self.places[w]),expected_prior=0)
        self.tracker._changes=()
        self.assertFalse(self.tracker.intact())
        with self.assertRaises(ValueError):self.memory.refresh()
    def test_untracked_source_mutation_fails_closed(self):
        self.body.revoke(self.receipts[self.ids[0]][0])
        self.assertTrue(all(x[0]=='stale'for x in self.memory.read_batch(self.keys)))
        with self.assertRaises(ValueError):self.memory.refresh()
    def test_cross_context_shift(self):
        w=self.ids[2];state=self.states[w];old=self.places[w];newplace=('lab','other-context',7)
        for g in ('red','blue'):
            self.tracker.write(report('obs-'+w,g,w,state,revision=1,place=newplace),expected_prior=0)
        new=self.memory.refresh();keys=self.keys+(key(w,newplace),)
        truth=source_truth(self.body,keys);check(keys,new.read_batch(keys),truth)
        self.assertNotIn(key(w,old),truth);self.assertIn(key(w,newplace),truth)
        self.assertEqual(set(new._index),set(CompactGeneration.acquire(self.tracker,('sense',),21401,200000,300000)._index))
    def test_forged_generation_and_selected_payload_fail(self):
        corrupt=replace(self.memory,generation='0'*64)
        self.assertTrue(all(x[0]=='interference'for x in corrupt.read_batch(self.keys)))
        p=self.memory.pages[0];bad=replace(p,payload=bytes([p.payload[0]^1])+p.payload[1:])
        altered=replace(self.memory,pages=(bad,)+self.memory.pages[1:]);object.__setattr__(altered,'_trusted',self.memory.generation)
        self.assertEqual(altered.read_batch((p.slots[0].key,))[0][0],'interference')
        with self.assertRaises(ValueError):altered.refresh()
    def test_sticky_delete_and_mask_growth_preserve_unaffected_pages(self):
        old=CompactGeneration.acquire(self.tracker,('sense',),21401,200000,300000,locality='sticky')
        self.assertEqual([(p.width,p.geo,p.payload,p.slots)for p in old.pages],[(p.width,p.geo,p.payload,p.slots)for p in self.memory.pages])
        w=self.ids[1];old_page=old._index[self.keys[1]]
        for r in self.receipts[w]:self.tracker.revoke(r)
        new=old.refresh()
        self.assertEqual(new._stats['reused'],len(old.pages)-1)
        self.assertTrue(all(any(p is q for q in new.pages)for i,p in enumerate(old.pages)if i!=old_page))
        check(self.keys,new.read_batch(self.keys,FactorCache(8<<20)),source_truth(self.body,self.keys))
        w=self.ids[-1];state=dict(self.states[w]);state[42]=(.2,.3,.5)
        for g in ('red','blue'):self.tracker.write(report('obs-'+w,g,w,state,revision=1,place=self.places[w]),expected_prior=0)
        later=new.refresh();check(self.keys,later.read_batch(self.keys),source_truth(self.body,self.keys))
        self.assertGreaterEqual(later._stats['reused'],len(new.pages)-1)
    def test_context_local_refresh_only_affected_page(self):
        old=CompactGeneration.acquire(self.tracker,('sense',),21401,200000,300000,locality='context')
        w=self.ids[1];state={j:(p[1],p[2],p[0])for j,p in self.states[w].items()}
        for g in ('red','blue'):self.tracker.write(report('obs-'+w,g,w,state,revision=1,place=self.places[w]),expected_prior=0)
        new=old.refresh();self.assertEqual(new._stats['planned'],1)
        self.assertEqual(new._stats['reused'],len(old.pages)-1)
        self.assertLessEqual(new._stats['source_checks'],13)
        check(self.keys,new.read_batch(self.keys,FactorCache(1<<20)),source_truth(self.body,self.keys))
    def test_zero_cache_and_tiny_persistent_budget(self):
        cache=FactorCache(0);truth=source_truth(self.body,self.keys)
        check(self.keys,self.memory.read_batch(self.keys,cache),truth);self.assertEqual(cache.bytes,0)
        with self.assertRaises(ValueError):CompactGeneration.acquire(self.tracker,('sense',),21401,200000,1)

if __name__=='__main__':unittest.main()
