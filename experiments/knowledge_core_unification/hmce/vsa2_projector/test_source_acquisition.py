"""Source-qualified acquisition owner tests; detached synthetic geometry."""
import json
import unittest
from dataclasses import replace
from experiments.knowledge_core_unification.hmce.vsa2_projector.morph_benchmark import Stream
from experiments.knowledge_core_unification.hmce.vsa2_projector.experience import discover
from experiments.knowledge_core_unification.hmce.vsa2_projector.semantic_atlas import Catalog, Refused, _sha
from experiments.knowledge_core_unification.hmce.vsa2_projector.source_acquisition import SourceQualifiedAcquisition

class SourceAcquisitionTests(unittest.TestCase):
    def setUp(self):
        self.s=Stream(2046)
        self.owner=SourceQualifiedAcquisition("guard")
    def parts(self,k=0):
        s=self.s
        return (s.samples(k,72),s.samples(k,32),s.samples(4,48))
    def go(self,parts,*,owner=None,context=None,sensor=None,protect=(),expected=None):
        o=owner or self.owner
        return o.apply("discover",context or self.s.context,sensor or self.s.sensor,
                       *parts,protect=protect,expected_digest=expected or o.digest())
    def test_cross_acquisition_replay_reproduces_baseline_and_guard_refuses(self):
        parts=self.parts()
        legacy=Catalog("legacy")
        first=discover(legacy,self.s.context,self.s.sensor,*parts)
        self.assertEqual(len(first["born"]),1)
        novel_ctx="new-domain"
        renamed=tuple([replace(w,group="new-"+w.group,context=novel_ctx) for w in p] for p in parts)
        second=discover(legacy,novel_ctx,self.s.sensor,*renamed)
        self.assertEqual(len(second["born"]),1)
        self.assertEqual(len(self.go(parts)["born"]),1)
        before=self.owner.snapshot();old=self.owner.digest()
        with self.assertRaisesRegex(Refused,"source digest"):
            self.go(renamed,context=novel_ctx)
        self.assertEqual(before,self.owner.snapshot())
        self.assertEqual(old,self.owner.digest())
        restored=SourceQualifiedAcquisition.restore(before)
        self.assertEqual(restored.snapshot(),before)
        with self.assertRaisesRegex(Refused,"source digest"):
            self.go(renamed,owner=restored,context=novel_ctx)
        novel=self.parts(1)
        novel=tuple([replace(w,context=novel_ctx) for w in p] for p in novel)
        self.assertEqual(len(self.go(novel,owner=restored,context=novel_ctx)["born"]),1)
    def test_stale_group_and_copy_are_fail_closed(self):
        parts=self.parts()
        stale=self.owner.digest()
        self.go(parts)
        before=self.owner.snapshot()
        fresh=self.parts(1)
        with self.assertRaisesRegex(Refused,"stale"):
            self.go(fresh,expected=stale)
        duplicate=list(fresh[0]); duplicate[0]=replace(duplicate[0],group=parts[0][0].group)
        with self.assertRaisesRegex(Refused,"source digest or group"):
            self.go((duplicate,*fresh[1:]))
        self.assertEqual(self.owner.snapshot(),before)
        view=self.owner.view()
        novel_ctx="outside"
        novel=tuple([replace(w,context=novel_ctx) for w in p] for p in fresh)
        self.assertEqual(len(discover(view,novel_ctx,self.s.sensor,*novel)["born"]),1)
        self.assertEqual(self.owner.snapshot(),before)
    def test_split_noop_and_qualified_protection(self):
        self.go(self.parts())
        before=self.owner.snapshot()
        s=self.s;catalog=self.owner.view()
        protect=[w for w in s.samples(0,20) if catalog.route(w.point,w.context).status=="routed"]
        r=self.owner.apply("split",s.context,s.sensor,s.samples(0,160),s.samples(0,80),
                           s.samples(4,48),protect=protect,expected_digest=self.owner.digest())
        self.assertFalse(r["accepted"])
        self.assertEqual(self.owner.snapshot(),before)
        with self.assertRaisesRegex(Refused,"raw observed witness"):
            self.owner.apply("discover",s.context,s.sensor,*self.parts(1),
                             protected_reads=((protect[0].observation(),("role",)),),
                             expected_digest=self.owner.digest())
        self.assertEqual(self.owner.snapshot(),before)
    def test_noop_budget_and_snapshot_integrity(self):
        parts=self.parts()
        old=self.owner.snapshot()
        r=self.go((parts[0],parts[1],[]))
        self.assertEqual(r["source_pins_added"],0)
        self.assertEqual(self.owner.snapshot(),old)
        small=SourceQualifiedAcquisition("small",max_sources=100)
        before=small.snapshot()
        with self.assertRaisesRegex(Refused,"registry budget"):
            self.go(parts,owner=small)
        self.assertEqual(small.snapshot(),before)
        self.go(parts)
        raw=json.loads(self.owner.snapshot());raw["payload"]["source_groups"]=[]
        raw["sha256"]=_sha(raw["payload"])
        with self.assertRaisesRegex(Refused,"omits committed"):
            SourceQualifiedAcquisition.restore(json.dumps(raw))
