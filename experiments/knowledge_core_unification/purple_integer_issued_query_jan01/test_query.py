import unittest,dataclasses
from unittest.mock import patch
from .benchmark import Arm
from .interface import Adapter
from .query import Request,proposal_batch
from .certificate import audit,validate_issue
from . import certificate as certmod
from .world import operations
from ..hkb.lattice import Field
from ..hkb.bound_world import read_packet
from ..purple_hkb_sparse_route_certificate_jan01.adapter import Route
from ..purple_hkb_delta_issuance_jan01.issuance import Write
from ..purple_compact_relational_cue_jan01.world import write_packet
class Tests(unittest.TestCase):
    def make(self,mode='integer_fast',seed=24201):
        a=Arm(mode,seed,24,'correlated',12);ids=list(a.f);w=ids[0];r=Route(a.p[w],'sense','agent','patient',a.f[w]);return a,Request((r,),top_k=1),read_packet(w,place=a.p[w])
    def test_batch_full_public_parity(self):
        for mode in ('stock_flat','stock_hkb','flat_lattice','geo_lattice','integer_fast'):
            a,q,p=self.make(mode);x=a.sel.propose_batch((q,q));y=a.all.propose_batch((q,q));self.assertEqual(x.frames,y.frames);self.assertEqual(x.frames[0].status,'ambiguous')
            self.assertGreater(x.stats['eligible_scores'],x.stats['displayed']);self.assertGreaterEqual(x.stats['source_fact_reads'],2);self.assertLess(x.stats['source_fact_reads'],y.stats['source_fact_reads'])
            self.assertTrue(a.sel.verify_proposal(x.frames[0],q.routes,top_k=1));self.assertFalse(x.frames[0].execution_permitted)
            self.assertEqual(a.sel.read(p),a.all.read(p));self.assertTrue(a.sel.verify_read(a.sel.read(p),p))
    def test_hidden_decoder_tamper(self):
        a,q,p=self.make();x=a.sel.propose_batch((q,));visible=x.frames[0].routes[0]['hits'][0]['address'];orig=certmod.decode
        def tampered(x,page,cache=None):
            f=orig(x,page,cache)
            if f:
                k=next((k for k in f if k!=visible),None)
                if k is not None:
                    rows=list(f[k].rows);i,l,v=rows[0];rows[0]=(i,(l+1)%64,v);f=dict(f);f[k]=Field(tuple(rows))
            return f
        with patch.object(certmod,'decode',side_effect=tampered):
            y=a.sel.propose_batch((q,));self.assertEqual(y.frames[0].status,'interference');self.assertEqual(y.frames[0].routes,())
    def test_hidden_slot_omission(self):
        a,q,p=self.make();g=a.g;k=next(iter(g._page_pins));saved=g._page_pins.pop(k)
        try:
            self.assertEqual(a.sel.propose(q.routes,top_k=1).status,'interference')
            with self.assertRaises(ValueError):validate_issue(g.issued)
        finally:g._page_pins[k]=saved
    def test_certificate_tamper(self):
        a,q,p=self.make();c=a.sel._certificate;a.sel._certificate=dataclasses.replace(c,pages=c.pages[:-1])
        self.assertEqual(a.sel.propose(q.routes,top_k=1).status,'interference')
    def test_weak_epoch_refresh_and_stale(self):
        a,q,p=self.make();g=a.g;old=g.issued;c=a.sel._certificate;prior=a.sel.propose(q.routes,top_k=1);read=a.sel.read(p)
        op=operations(a.f,a.p,a.r)[1][1];x=a.update(op);self.assertEqual(x['old_generation'],x['generation']);self.assertEqual(x['old_source'],x['source']);self.assertGreater(x['epoch'],x['old_epoch']);self.assertFalse(old.current())
        self.assertEqual(x['certificate']['source_fact_reads'],0);self.assertEqual(proposal_batch(old,(q,),a.cache,c).frames[0].status,'stale_or_pending')
        self.assertFalse(a.sel.verify_proposal(prior,q.routes,top_k=1));self.assertFalse(a.sel.verify_read(read,p))
        self.assertEqual(proposal_batch(g.issued,(q,),a.cache,c).frames[0].status,'interference')
    def test_pending_memory(self):
        a,q,p=self.make();g=a.g;old=g.issued;g.combined_budget=g.allocation()['combined'];d=g.commit(g.prepare(old,operations(a.f,a.p,a.r)[0][1]));c=g.build_candidate(d)
        with self.assertRaises(ValueError):g.issue(c,d)
        self.assertEqual(a.sel.propose(q.routes,top_k=1).status,'pending_memory');self.assertEqual(a.sel.read(p).geometry['status'],'pending_memory')
        self.assertIs(g.pending,d);self.assertFalse(old.current())
    def test_work_and_certificate_budget(self):
        a,q,p=self.make();out=proposal_batch(a.g.issued,(q,),a.cache,a.sel._certificate,work_cap=1)
        self.assertEqual(out.frames[0].status,'budget');self.assertEqual(out.stats['decoded_pages'],0)
        z=Adapter(a.g,a.cache,certificate_cap=1);self.assertEqual(z.propose(q.routes,top_k=1).status,'budget')
    def test_source_revision_and_revoke_refresh(self):
        a,q,p=self.make(seed=24203);g=a.g;before=a.sel._certificate
        for name,op in operations(a.f,a.p,a.r):
            stats=a.update(op);assert stats['certificate']['source_fact_reads']>=0
            x=a.sel.propose(q.routes,top_k=1);y=a.all.propose(q.routes,top_k=1);self.assertEqual(x,y)
        self.assertFalse(before.current(g.issued));self.assertTrue(a.sel._certificate.current(g.issued))
    def test_per_request_page_budget(self):
        a,q,p=self.make();small=dataclasses.replace(q,max_pages=1);r=a.sel.propose_batch((small,q));s=a.all.propose_batch((small,q));self.assertEqual(r.frames,s.frames)
        self.assertIn(r.frames[0].status,('budget','ambiguous'))
        self.assertEqual(r.frames[1],a.sel.propose(q.routes,top_k=1))
if __name__=='__main__':unittest.main()
