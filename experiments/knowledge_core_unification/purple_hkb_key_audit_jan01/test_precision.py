import unittest
from unittest.mock import patch
from dataclasses import replace
from ..hkb.bound_world import world,report
from ..hkb.body import KnowledgeBody,_id
from ..hkb.hybrid_pages import HybridMemory
from ..purple_hkb_delta_issuance_jan01.guard import ATLAS_SNAPSHOT
from ..purple_hkb_complete_issuance_jan01.complete import CompleteSeal
from ..purple_hkb_delta_issuance_jan01.issuance import Write,Revoke
from ..purple_hkb_compact_issuance_jan01.directory import seal
from .issuance import Gate
from .guard import AuditJournal

class Tests(unittest.TestCase):
    def setUp(self):
        self.w=world(270401,24);self.o=self.w.body;self.a=self.o._atlas
        self.g=Gate(HybridMemory.acquire(self.o,("sense",),width=256,seed=270401),self.o)
    def op(self):
        return Write(report("obs-held-1","red","held-1",self.w.states["held-2"],revision=1),0)
    def snapshot(self):
        o=self.o;a=self.a
        return dict(issued=self.g.issued,root=self.g.issued.root,atlas=tuple(getattr(a,k) for k in ATLAS_SNAPSHOT),
            owner=tuple(getattr(o,k) for k in ("_active","_postings","_counts","_members","_journal")),
            active=dict(o._active),post={k:(v,dict(v)) for k,v in o._postings.items()},
            members={k:(v,set(v)) for k,v in o._members.items()},counts=dict(o._counts),journal=tuple(o._journal),
            incidence=dict(self.g.incidence.sources))
    def exact_rollback(self,s):
        o=self.o;a=self.a;self.assertIs(self.g.issued,s["issued"]);self.assertIs(self.g.issued.root,s["root"])
        self.assertTrue(self.g.issued.current())
        for k,v in zip(ATLAS_SNAPSHOT,s["atlas"]):
            current=getattr(a,k)
            if isinstance(v,(int,bool)):self.assertEqual(current,v)
            else:self.assertIs(current,v)
        for k,v in zip(("_active","_postings","_counts","_members","_journal"),s["owner"]):self.assertIs(getattr(o,k),v)
        self.assertEqual(dict(o._active),s["active"])
        self.assertTrue(all(o._active[k] is v for k,v in s["active"].items()))
        self.assertEqual(set(o._postings),set(s["post"]));self.assertEqual(set(o._members),set(s["members"]))
        for k,(v,rows) in s["post"].items():
            self.assertIs(o._postings[k],v);self.assertEqual(dict(v),rows)
        for k,(v,rows) in s["members"].items():
            self.assertIs(o._members[k],v);self.assertEqual(set(v),rows)
        self.assertEqual(dict(o._counts),s["counts"]);self.assertEqual(tuple(o._journal),s["journal"])
        self.assertTrue(all(self.g.incidence.sources[k] is v for k,v in s["incidence"].items()))
    def refused(self,patcher,regex):
        s=self.snapshot()
        with patcher:
            with self.assertRaisesRegex(ValueError,regex):self.g.commit(self.g.prepare(self.g.issued,[self.op()]))
        self.exact_rollback(s)
    def test_same_cardinality_postings_unrelated_event(self):
        real=KnowledgeBody._touch
        def wrong(o,row,delta):
            real(o,row,delta)
            if delta==1:
                k=tuple(o._keys(row))[1];hits=o._postings[k]
                other=next(e for e in hits if e!=_id(row.scope,row.event))
                count=hits.pop(other);hits["foreign-event"]=count
        self.refused(patch.object(KnowledgeBody,"_touch",wrong),"unregistered precise mutation key")
    def test_same_cardinality_chart_unrelated_member(self):
        real=KnowledgeBody._touch
        def wrong(o,row,delta):
            real(o,row,delta)
            if delta==1:
                members=o._members[row.chart_key];other=next(s for s in members if s!=row.source)
                members.remove(other);members.add("foreign-source")
        self.refused(patch.object(KnowledgeBody,"_touch",wrong),"unregistered precise mutation key")
    def test_swallowed_wrong_key_attempt_still_refused(self):
        real=KnowledgeBody._touch
        def wrong(o,row,delta):
            real(o,row,delta)
            if delta==1:
                try:o._members[row.chart_key].add("foreign-source")
                except ValueError:pass
        self.refused(patch.object(KnowledgeBody,"_touch",wrong),"key audit rejected operation")
    def test_whole_populated_posting_replacement(self):
        real=KnowledgeBody._touch
        def wrong(o,row,delta):
            real(o,row,delta)
            if delta==1:
                k=tuple(o._keys(row))[1];hits=dict(o._postings[k]);other=next(e for e in hits if e!=_id(row.scope,row.event))
                count=hits.pop(other);hits["foreign-event"]=count;o._postings[k]=hits
        self.refused(patch.object(KnowledgeBody,"_touch",wrong),"unregistered structural replacement")
    def test_whole_populated_chart_replacement(self):
        real=KnowledgeBody._touch
        def wrong(o,row,delta):
            real(o,row,delta)
            if delta==1:o._members[row.chart_key]=set(o._members[row.chart_key])
        self.refused(patch.object(KnowledgeBody,"_touch",wrong),"unregistered structural replacement")
    def test_direct_allowed_value_still_exact(self):
        real=KnowledgeBody._touch
        def wrong(o,row,delta):
            real(o,row,delta)
            if delta==1:
                k=next(o._keys(row));o._postings[k][_id(row.scope,row.event)]+=1
        self.refused(patch.object(KnowledgeBody,"_touch",wrong),"changed source incidence disagreement")
    def test_replaced_owner_map_rollback(self):
        real=KnowledgeBody._touch
        def wrong(o,row,delta):
            real(o,row,delta)
            if delta==1:o._members=dict(o._members)
        self.refused(patch.object(KnowledgeBody,"_touch",wrong),"changed guarded owner container")
    def test_hidden_unrelated_atlas_event_same_cardinality(self):
        cls=type(self.a);real=cls._stage_index
        def wrong(a,old,new):
            staged=real(a,old,new);victim=("event",_id("lab","obs-held-5"));other=("event",_id("lab","obs-held-6"))
            staged[victim]=staged[other]
            return staged
        self.refused(patch.object(cls,"_stage_index",wrong),"unregistered Atlas witness index replacement")
    def test_changed_atlas_edge_unrelated_witness_order(self):
        cls=type(self.a);real=cls._stage_index
        def wrong(a,old,new):
            staged=real(a,old,new)
            key=next(k for k in staged if k[0]=="edge" and len(staged[k])>8)
            values=list(staged[key]);values[0],values[1]=values[1],values[0];staged[key]=tuple(values)
            return staged
        self.refused(patch.object(cls,"_stage_index",wrong),"changed unrelated Atlas witness identity")
    def test_unrelated_source_entry_replacement(self):
        cls=type(self.a);real=cls.register
        def wrong(a,owner,r,**kw):
            pin=real(a,owner,r,**kw);a._sources["obs-held-5.red"]=a._sources["obs-held-6.red"]
            return pin
        self.refused(patch.object(cls,"register",wrong),"unregistered Atlas source/head replacement")
    def test_replay_with_unrelated_atlas_index_replacement(self):
        cls=type(self.a);real=cls.register;s=self.snapshot()
        packet=report("obs-held-1","red","held-1",self.w.states["held-1"],revision=0)
        def wrong(a,owner,r,**kw):
            pin=real(a,owner,r,**kw);changed=dict(a._index)
            changed[("event",_id("lab","obs-held-5"))]=changed[("event",_id("lab","obs-held-6"))]
            a._index=changed;return pin
        with patch.object(cls,"register",wrong):
            with self.assertRaisesRegex(ValueError,"unregistered Atlas witness index replacement"):
                self.g.commit(self.g.prepare(self.g.issued,[Write(packet,0)]))
        self.exact_rollback(s)
    def test_exact_journal_payload(self):
        real=AuditJournal.append
        def wrong(j,value):real(j,("revoke",("wrong",)))
        self.refused(patch.object(AuditJournal,"append",wrong),"source journal receipt mismatch")
    def test_multiple_revisions_and_replay_same_source_in_batch(self):
        op=self.op();rev2=Write(report("obs-held-1","red","held-1",self.w.states["held-3"],revision=2),1)
        replay=Write(op.packet,1)
        d=self.g.commit(self.g.prepare(self.g.issued,[op,replay,rev2]))
        out=self.g.issue(self.g.issued.memory.refresh(),d)
        self.assertTrue(out.current());self.assertEqual(out.metrics["writes"],2)
        self.assertLessEqual(out.metrics["max_precise_preimages"],12)
        self.assertEqual(out.count,CompleteSeal.issue(out.memory,self.o).count)
    def test_move_source_context_and_identity_then_restore(self):
        # Same exact source ID, genuine revision; both old/new chart and
        # address keys must be authorized from the two actual source rows.
        move=Write(report("obs-held-1","red","held-2",self.w.states["held-2"],revision=1,place=("lab","south",7)),0)
        restore=Write(report("obs-held-1","red","held-1",self.w.states["held-1"],revision=2),1)
        d=self.g.commit(self.g.prepare(self.g.issued,[move]))
        out=self.g.issue(self.g.issued.memory.refresh(),d)
        self.assertTrue(out.current());self.assertGreater(out.metrics["max_precise_preimages"],6)
        self.assertLessEqual(out.metrics["max_precise_preimages"],12)
        self.assertEqual(out.count,CompleteSeal.issue(out.memory,self.o).count)
        d=self.g.commit(self.g.prepare(out,[restore]))
        restored=self.g.issue(out.memory.refresh(),d)
        self.assertTrue(restored.current())
        self.assertEqual(restored.count,CompleteSeal.issue(restored.memory,self.o).count)
    def test_exact_rollback_wide_stale_cas(self):
        s=self.snapshot();names=[f"held-{i}" for i in range(1,20)]
        ops=[Write(report("obs-"+w,g,w,self.w.states["held-0"],revision=1),0) for w in names for g in ("red","blue")]
        ops[-1]=replace(ops[-1],expected_prior=99)
        with self.assertRaises(ValueError):self.g.commit(self.g.prepare(self.g.issued,ops))
        self.exact_rollback(s)
        d=self.g.commit(self.g.prepare(self.g.issued,[self.op()]));self.assertTrue(self.g.issue(self.g.issued.memory.refresh(),d).current())

if __name__=="__main__":unittest.main()
