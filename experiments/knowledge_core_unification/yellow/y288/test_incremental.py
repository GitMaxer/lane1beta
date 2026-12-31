import unittest
from dataclasses import replace
import numpy as np
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME,report
from experiments.knowledge_core_unification.hkb.superposition import Memory
from ..y286.bridge import Bridge,qualified
from .incremental import IncrementalBridge
class TestIncremental(unittest.TestCase):
    def test_exact_parity(self):
        w=world(13379,48);m=Memory.acquire(w.body,('sense',),width=256,seed=12)
        a=Bridge(m,'native',np.eye(4),('g',),capacity=32);b=IncrementalBridge(m,'native',np.eye(4),('g',),capacity=32)
        names=list(w.states);x=np.ones((2,4));y=x*.8
        for s in names[:24]:
            k=(*HOME,'sense','agent',s,'patient');p,pins=qualified(m,k)
            for z in (a,b):z.admit('g',k,0,p,pins,'fixture-physical',x,y,expected_root=z.roots()['g'])
        self.assertEqual(a.roots(),b.roots())
        for s in (names[30],names[0],names[1]):
            if s==names[1]:w.body.write(report('obs-'+s,'red',s,w.states[s],revision=1),expected_prior=0)
            else:w.body.revoke(w.receipts[s][0])
            m=m.refresh();ref=a.refresh(m);out=b.refresh(m)
            self.assertEqual(ref['roots'],out['roots']);self.assertEqual(ref['revoked'],out['revoked'])
            np.testing.assert_array_equal(a.predict(x,a.compile('g',.1)),b.predict(x,b.compile('g',.1)))
    def test_rehashed_old_page_cannot_hide_source_change(self):
        w=world(41,12);m=Memory.acquire(w.body,('sense',));b=IncrementalBridge(m,'native',np.eye(2),('g',))
        s=next(iter(w.states));k=(*HOME,'sense','agent',s,'patient');p,pins=qualified(m,k);x=np.ones((2,2))
        b.admit('g',k,0,p,pins,'fixture',x,x,expected_root=b.roots()['g'])
        w.body.revoke(w.receipts[s][0])
        from experiments.knowledge_core_unification.hkb.superposition import _directory
        from hashlib import sha256
        h=sha256(_directory(w.body,m.predicates,m.width,m.seed,m.pages))
        for page in m.pages:h.update(page.signal)
        forged=replace(m,epoch=w.body._atlas.epoch,generation=h.hexdigest())
        self.assertTrue(forged.current() and forged.content_current())
        self.assertEqual(b.refresh(forged)['revoked'],1)

    def test_rehashed_slot_proof_refused(self):
        w=world(44,12);m=Memory.acquire(w.body,('sense',));s=next(iter(w.states));k=(*HOME,'sense','agent',s,'patient')
        p,pins=qualified(m,k);x=np.ones((2,2));g=IncrementalBridge(m,'native',np.eye(2),('g',))
        g.admit('g',k,0,p,pins,'fixture',x,x,expected_root=g.roots()['g'])
        pages=tuple(replace(page,slots=tuple(replace(slot,proof='0'*64) if slot.key==k else slot for slot in page.slots)) for page in m.pages)
        from experiments.knowledge_core_unification.hkb.superposition import _directory
        from hashlib import sha256
        h=sha256(_directory(w.body,m.predicates,m.width,m.seed,pages))
        for page in pages:h.update(page.signal)
        forged=replace(m,pages=pages,generation=h.hexdigest());self.assertTrue(forged.content_current())
        self.assertEqual(forged.recover(k)[0],'recovered')
        with self.assertRaises(ValueError):qualified(forged,k)
        self.assertEqual(g.refresh(forged)['revoked'],1)
