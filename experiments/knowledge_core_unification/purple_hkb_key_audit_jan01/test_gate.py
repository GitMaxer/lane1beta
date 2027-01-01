import unittest
from dataclasses import replace
from .issuance import Gate,Write,Revoke
from ..purple_hkb_compact_issuance_jan01.directory import records
from ..hkb.bound_world import HOME,report,world
from ..hkb.superposition import Memory,_probe
from ..hkb.joint import factual
from ..purple_hkb_complete_issuance_jan01.complete import CompleteSeal,_source_inventory
from ..purple_hkb_complete_issuance_jan01.test_complete import fixture,substitute

class Tests(unittest.TestCase):
    def setUp(self):
        self.w,self.m,self.q=fixture(268201)
        self.g=Gate(self.m,self.w.body)
    def ops(self,who="held-1"):
        return tuple(Write(report("obs-"+who,g,who,self.w.states["held-2"],revision=1),0) for g in ("red","blue"))
    def issue(self,ops):
        p=self.g.prepare(self.g.issued,ops);d=self.g.commit(p)
        return d,self.g.issued.memory.refresh()
    def exact(self,issued):
        f=CompleteSeal.issue(issued.memory,self.w.body)
        expected={k:(hex(slot.mask),slot.proof) for k,(slot,field) in _source_inventory(self.w.body,("sense",)).items()}
        self.assertEqual(records(issued.root),expected)
        self.assertEqual(issued.count,f.count)
    def test_hidden_competitor_omission_suppression(self):
        d,candidate=self.issue(self.ops())
        key=(*HOME,"sense","agent","duplicate","patient")
        for remove in (True,False):
            bad=substitute(candidate,key,remove)
            self.assertTrue(bad.content_current())
            with self.assertRaises(ValueError):self.g.issue(bad,d)
        self.assertFalse(self.g.issued.current())
        out=self.g.issue(candidate,d)
        self.exact(out)
        self.assertEqual(out.query(self.q,top_k=1).status,"ambiguous")
    def test_forged_diff_and_stale(self):
        d,candidate=self.issue(self.ops())
        with self.assertRaises(ValueError):self.g.issue(candidate,replace(d,affected=()))
        with self.assertRaises(ValueError):self.g.issue(self.m,d)
        other,_,_=fixture(268202)
        with self.assertRaises(ValueError):self.g.issue(Memory.acquire(other.body,("sense",),seed=268202),d)
        self.g.issue(candidate,d);self.exact(self.g.issued)
    def test_cancel_reorder_and_replay(self):
        prior=self.g.issued;p=self.g.prepare(prior,self.ops())
        self.g.cancel(p)
        self.assertTrue(prior.current())
        q=self.g.prepare(prior,self.ops())
        with self.assertRaises(ValueError):self.g.commit(p)
        d=self.g.commit(q);c=prior.memory.refresh();out=self.g.issue(c,d)
        with self.assertRaises(ValueError):self.g.commit(q)
        self.assertFalse(prior.current());self.exact(out)
    def test_partial_transaction_rollback(self):
        prior=self.g.issued
        old_epoch=self.w.body._atlas.epoch
        old_active=dict(self.w.body._active);old_postings={k:dict(v) for k,v in self.w.body._postings.items()}
        old_history=self.w.body._atlas._history
        a,b=self.ops();p=self.g.prepare(prior,[a,replace(b,expected_prior=99)])
        with self.assertRaises(ValueError):self.g.commit(p)
        self.assertEqual(self.w.body._atlas.epoch,old_epoch)
        self.assertIs(self.w.body._atlas._history,old_history)
        self.assertEqual(dict(self.w.body._active),old_active)
        self.assertEqual({k:dict(v) for k,v in self.w.body._postings.items()},old_postings)
        self.assertTrue(prior.current())
        self.exact(prior)
        # A subsequent legitimate batch succeeds with original revision.
        d,c=self.issue(self.ops());self.exact(self.g.issue(c,d))
    def test_unmanaged_posting_removal(self):
        with self.assertRaisesRegex(ValueError,"unmanaged"):
            self.w.body._postings.pop((*HOME,"sense","agent","duplicate"))
        self.assertFalse(self.g.issued.current())
    def test_unmanaged_nested_posting_removal(self):
        hits=self.w.body._postings[(*HOME,"sense","agent","duplicate")]
        with self.assertRaisesRegex(ValueError,"unmanaged"):hits.clear()
        self.assertFalse(self.g.issued.current())
    def test_unmanaged_atlas_replacement(self):
        self.w.body._atlas._index={}
        self.assertFalse(self.g.issued.current())
    def test_unregistered_source_write(self):
        # Direct owner.write is outside gate. Atlas may advance prior to guarded
        # active-map mutation; no trusted issue is possible.
        op=self.ops()[0]
        with self.assertRaises(ValueError):self.w.body.write(op.packet,expected_prior=op.expected_prior)
        self.assertFalse(self.g.issued.current())
    def test_event_reverse_cross_context(self):
        who="held-1";state=self.w.states[who]
        new=Write(report("obs-"+who,"green",who,state,place=("lab","south",7)),None)
        d,c=self.issue([new]);issued=self.g.issue(c,d)
        self.exact(issued)
        self.assertTrue(any(k[:3]==HOME and k[5]==who for k in d.affected))
        self.assertTrue(any(k[1]=="south" for k in d.affected))
    def test_revoke_reacquire(self):
        receipts=self.w.receipts["held-2"]
        d,c=self.issue([Revoke(receipts[0]),Revoke(receipts[1])])
        new=self.g.issue(c,d);self.exact(new)
        self.assertNotIn((*HOME,"sense","agent","held-2","patient"),records(new.root))
    def test_prebootstrap_hidden_atlas_evidence(self):
        from ..hkb.body import _id
        w,m,q=fixture(268203);atlas=w.body._atlas
        key=("event",_id("lab","dup"))
        self.assertEqual(len(atlas._index[key]),2)
        atlas._index[key]=atlas._index[key][:1]
        bad=substitute(m,(*HOME,"sense","agent","duplicate","patient"),True)
        # At original root 7d94e4d the full issuer accepts this because
        # it trusts Atlas event membership. A future corrected issuer may
        # reject earlier; the incremental gate must refuse in either case.
        try:
            self.assertTrue(CompleteSeal.issue(bad,w.body).current())
        except ValueError:
            pass
        with self.assertRaisesRegex(ValueError,"Atlas event witness inventory"):
            Gate(bad,w.body)
    def test_prebootstrap_counts_disagreement(self):
        w,m,q=fixture(268204)
        key=next(iter(w.body._counts));w.body._counts[key]+=1
        with self.assertRaises(ValueError):Gate(m,w.body)
    def test_retained_alias_detached(self):
        w,m,q=fixture(268205)
        old_atlas_index=w.body._atlas._index
        old_postings=w.body._postings
        gate=Gate(m,w.body)
        old_atlas_index.clear();old_postings.clear()
        self.assertTrue(gate.issued.current())
        self.assertEqual(gate.issued.query(q,top_k=1).status,"ambiguous")
    def test_journal_mutation_refused(self):
        with self.assertRaises(ValueError):self.w.body._journal.clear()
        self.assertFalse(self.g.issued.current())
    def test_hybrid_and_budget_page_layouts(self):
        from ..hkb.hybrid_pages import HybridMemory
        from ..hkb.budget_pages import BudgetMemory
        for kind in ("hybrid","budget"):
            w=world(268211 if kind=="hybrid" else 268213,n=12)
            m=(HybridMemory.acquire(w.body,("sense",),width=256,seed=268211) if kind=="hybrid" else
               BudgetMemory.acquire(w.body,("sense",),budget=20000,seed=268213))
            gate=Gate(m,w.body)
            ops=[Write(report("obs-held-1",g,"held-1",w.states["held-2"],revision=1),0) for g in ("red","blue")]
            d=gate.commit(gate.prepare(gate.issued,ops));out=gate.issue(m.refresh(),d)
            self.assertTrue(out.current())
            full=CompleteSeal.issue(out.memory,w.body)
            self.assertEqual(out.count,full.count)
            self.assertEqual(records(out.root),{k:(hex(slot.mask),slot.proof) for k,(slot,f) in
                 _source_inventory(w.body,("sense",)).items()})
    def test_bootstrap_from_existing_complete_issuance(self):
        w,m,q=fixture(268231);prior=CompleteSeal.issue(m,w.body)
        gate=Gate(m,w.body,prior=prior)
        self.assertTrue(gate.issued.current())
        self.assertEqual(gate.issued.count,prior.count)
        with self.assertRaisesRegex(ValueError,"stale or foreign"):
            Gate(self.m,self.w.body,prior=prior)
    def test_old_issued_page_tamper(self):
        d,c=self.issue(self.ops())
        p=self.m.pages[0]
        original=p.signal
        object.__setattr__(p,"signal",bytes(len(original)))
        try:
            with self.assertRaises(ValueError):self.g.issue(c,d)
        finally:object.__setattr__(p,"signal",original)
        self.exact(self.g.issue(c,d))

if __name__=="__main__":unittest.main()
