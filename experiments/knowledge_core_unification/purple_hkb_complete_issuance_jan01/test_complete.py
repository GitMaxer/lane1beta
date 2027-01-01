import unittest
from dataclasses import replace
from hashlib import sha256
import numpy as np
from .complete import CompleteSeal, CompleteSession
from ..hkb.bound_world import HOME,world,record
from ..hkb.superposition import Memory,_directory,_probe,values
from ..hkb.hybrid_pages import HybridMemory
from ..hkb.budget_pages import BudgetMemory
from ..hkb.sealed_read import SealedMemory
from ..hkb.joint import factual
from ..hkb.lattice import Field
from ..purple_hkb_sparse_route_certificate_jan01.adapter import Session,Route


def fixture(seed, width=256):
    w=world(seed,12,reserved=('duplicate',))
    m=Memory.acquire(w.body,('sense',),width=width,seed=seed)
    cue=factual(w.body,_probe((*HOME,'sense','agent','held-0','patient'))).paired
    record(w.body,'dup','duplicate',w.states['held-0'])
    return w,m.refresh(),(Route(HOME,'sense','agent','patient',cue),)


def substitute(m,key,remove=False):
    pages=[]
    for page in m.pages:
        if not any(z.key==key for z in page.slots):pages.append(page);continue
        fields=page.unbind(m.seed);slots=page.slots
        if remove:slots=tuple(z for z in slots if z.key!=key)
        else:
            old=fields[key];fields[key]=Field(tuple((i,63-l,(0.,0.,1.)) for i,l,w in old.rows))
        if not slots:continue
        blank=replace(page,slots=slots,signal=bytes(len(page.signal)))
        v=blank.design(m.seed)@np.concatenate([values(fields[z.key]) for z in slots])
        pages.append(replace(blank,signal=v.astype('<f8').tobytes()))
    pages=tuple(pages);h=sha256(_directory(m.owner,m.predicates,m.width,m.seed,pages))
    for p in pages:h.update(p.signal)
    return replace(m,pages=pages,generation=h.hexdigest())


class TestComplete(unittest.TestCase):
    def setUp(self):self.w,self.m,self.q=fixture(18501)
    def test_missing_competitor(self):
        good=CompleteSession(SealedMemory(self.m),self.w.body)
        self.assertEqual(good.query(self.q,top_k=1).status,'ambiguous')
        bad=substitute(self.m,(*HOME,'sense','agent','duplicate','patient'),True)
        self.assertTrue(bad.content_current())
        self.assertEqual(Session(SealedMemory(bad),self.w.body).query(self.q,top_k=1).status,'candidate_only')
        with self.assertRaisesRegex(ValueError,'incomplete source inventory'):
            CompleteSession(SealedMemory(bad),self.w.body)
    def test_suppressed_nonreturning_competitor(self):
        bad=substitute(self.m,(*HOME,'sense','agent','duplicate','patient'))
        self.assertTrue(bad.content_current())
        self.assertEqual(Session(SealedMemory(bad),self.w.body).query(self.q,top_k=1).status,'candidate_only')
        with self.assertRaisesRegex(ValueError,'suppressed or replaced'):
            CompleteSession(SealedMemory(bad),self.w.body)
    def test_missing_source_incidence(self):
        prefix=(*HOME,'sense','agent','duplicate')
        self.w.body._postings.pop(prefix)
        with self.assertRaisesRegex(ValueError,'source incidence'):
            CompleteSeal.issue(self.m,self.w.body)
    def test_foreign_stale_and_reissue(self):
        good=CompleteSession(SealedMemory(self.m),self.w.body)
        other,_,_=fixture(18503)
        with self.assertRaises(ValueError):CompleteSeal.issue(self.m,other.body)
        record(self.w.body,'obs-held-1','held-1',self.w.states['held-2'],revision=1)
        self.assertFalse(good.current())
        with self.assertRaises(ValueError):good.query(self.q)
        new=CompleteSession(SealedMemory(self.m.refresh()),self.w.body)
        self.assertTrue(new.current())
    def test_mutated_index_and_reader(self):
        s=SealedMemory(self.m);good=CompleteSession(s,self.w.body)
        object.__setattr__(s,'_starts',s._starts[::-1]);self.assertFalse(good.current())
        with self.assertRaises(ValueError):good.query(self.q)
        s=SealedMemory(self.m);good=CompleteSession(s,self.w.body)
        other,om,_=fixture(18503);good.reader.seal=SealedMemory(om)
        self.assertFalse(good.current())
    def test_internal_scalar_geometry_and_tamper(self):
        good=CompleteSession(SealedMemory(self.m),self.w.body)
        a=good.query(self.q,top_k=1);b=good.query(self.q,top_k=1,mode="scalar")
        self.assertEqual(a.route_outputs,b.route_outputs)
        self.assertEqual(a.status,b.status)
        with self.assertRaises(ValueError):good.query(self.q,reference_geometry=None)
        object.__setattr__(good._geometry,"_bounds",tuple(0 for _ in good._geometry._bounds))
        self.assertFalse(good.current())
        with self.assertRaises(ValueError):good.query(self.q)
    def test_hybrid_budget_issuance(self):
        for m in (HybridMemory.acquire(self.w.body,('sense',),width=256,seed=18501),
                  BudgetMemory.acquire(self.w.body,('sense',),budget=20000,seed=18501)):
            pin=CompleteSeal.issue(m,self.w.body);self.assertTrue(pin.current());self.assertGreater(pin.count,0)
            self.assertEqual(pin.directory_pin,CompleteSeal.issue(self.m,self.w.body).directory_pin)

if __name__=='__main__':unittest.main()
