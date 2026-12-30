"""Exact output parity and current evidence adversaries for detached cache."""
import unittest
import numpy as np
from experiments.knowledge_core_unification.hmce.qualified_cache import QualifiedAtlasRouter
from experiments.knowledge_core_unification.hmce import test_atlas_bridge
from experiments.knowledge_core_unification.hmce.schema import Profile


class QualifiedCacheTests(unittest.TestCase):
    def setUp(self):
        self.fx = test_atlas_bridge.AtlasTests()
        self.fx.setUp()
        f = self.fx
        self.fast = QualifiedAtlasRouter(f.view, "s", "object", f.router.examples)
        self.x = np.eye(64)[1]

    def test_exact_fresh_and_cached_outputs(self):
        for x in (self.x, np.eye(64)[0], np.ones(64), -self.x):
            self.assertEqual(self.fast.classify(x), self.fx.router.classify(x))
            self.assertEqual(self.fast.query(self.fx.cues,x,Profile({"hub":1})),
                             self.fx.router.query(self.fx.cues,x,Profile({"hub":1})))
        self.assertEqual(self.fast.fit_rebuilds, 1)

    def test_revoke_clears_and_refuses(self):
        self.fast.classify(self.x)
        self.fx.atlas.revoke(self.fx.owner,self.fx.pins[1])
        for router in (self.fast,self.fx.router):
            with self.assertRaises(ValueError): router.classify(self.x)
        self.assertIsNone(self.fast._derived)

    def test_conflict_and_recovery(self):
        base = self.fast.classify(self.x)
        f=self.fx
        p=f.record(f.anchors[0],"cache-conflict",True)
        with self.assertRaises(ValueError): self.fast.classify(self.x)
        self.assertIsNone(self.fast._derived)
        f.atlas.revoke(f.owner,p)
        self.assertEqual(self.fast.classify(self.x),base)
        self.assertEqual(self.fast.fit_rebuilds,2)

    def test_current_same_category_distinct_evidence_refits(self):
        self.fast.classify(self.x)
        f=self.fx
        p=f.record(f.anchors[0],"independent-corroboration",False)
        self.assertEqual(self.fast.classify(self.x),f.router.classify(self.x))
        self.assertEqual(self.fast.fit_rebuilds,2)
        f.atlas.revoke(f.owner,p)
        self.assertEqual(self.fast.classify(self.x),f.router.classify(self.x))
        self.assertEqual(self.fast.fit_rebuilds,3)

    def test_no_duplicate_after_warm_cache(self):
        self.fast.classify(self.x)
        self.fast.examples *= 2
        with self.assertRaises(ValueError): self.fast.classify(self.x)
        self.assertIsNone(self.fast._derived)

    def test_unrelated_epoch_change_refits(self):
        from test_knowledge_core import row
        f=self.fx
        expected=self.fast.classify(self.x)
        f.core.add_anchor("different", np.eye(64)[12])
        row(f.core,"s","other-row",("different","different","different"))
        self.assertEqual(self.fast.classify(self.x),expected)
        self.assertEqual(self.fast.fit_rebuilds,2)


class EpochQualifiedCacheTests(QualifiedCacheTests):
    def setUp(self):
        super().setUp()
        from experiments.knowledge_core_unification.hmce.qualified_cache import EpochQualifiedAtlasRouter
        self.fast=EpochQualifiedAtlasRouter(self.fx.view,"s","object",self.fx.router.examples)

    def test_closed_owner_refuses_even_unchanged_epoch(self):
        self.fast.classify(self.x)
        self.fx.atlas.close(self.fx.owner)
        with self.assertRaises(ValueError): self.fast.classify(self.x)
        self.assertIsNone(self.fast._derived)

    def test_exact_cue_registration_required_on_reuse(self):
        self.fast.classify(self.x)
        # Simulate a revoked/missing cue receipt in an isolated adversarial
        # fixture; this is not a supported public UKC mutation.
        first=self.fx.router.examples[0][0]
        del self.fx.core._cue_receipts[first.witnesses[0][0]]
        with self.assertRaises(ValueError): self.fast.classify(self.x)
        self.assertIsNone(self.fast._derived)
