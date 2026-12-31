"""Same cue, different mutable knowledge, no target identity in search."""
import unittest
from dataclasses import replace
from experiments.knowledge_core_unification.global_merge import test_experience_core as fixture_module
from experiments.knowledge_core_unification.global_merge.experience_core import ExperienceCore
from experiments.knowledge_core_unification.hkb.bound_world import HOME,report
from experiments.knowledge_core_unification.hkb.joint import factual
from experiments.knowledge_core_unification.hkb.superposition import _probe
from experiments.knowledge_core_unification.hkb.contract import decode

class ExperienceSearch(unittest.TestCase):
    def test_candidate_moves_when_knowledge_changes(self):
        fixture=fixture_module.ExperienceCoreTests();fixture.setup_world(9751)
        core=fixture.core;parts=fixture.cohort()
        core.acquire(HOME[1],fixture.s.sensor,*parts,expected_digest=core.digest())
        view=fixture.s.samples(0,1)[0].point
        _,b=core.views();key=(*HOME,"sense","agent","held-0","patient")
        cue=factual(b,_probe(key)).paired
        def search(c):
            result=c.search(HOME,"sense","agent","patient",cue,view)
            accelerated=c.search(HOME,"sense","agent","patient",cue,view,sealed=True)
            self.assertEqual(replace(accelerated,search=replace(accelerated.search,decoded_pages=result.search.decoded_pages)),result)
            scalar=c.search(HOME,"sense","agent","patient",cue,view,sealed=True,geometry_bound=True)
            self.assertEqual(replace(scalar,search=replace(scalar.search,decoded_pages=result.search.decoded_pages)),result)
            for dual in (False,True):
                frame=c.search(HOME,"sense","agent","patient",cue,view,sealed=True,
                               adaptive_bound=True,geometry_bound=dual)
                exact=replace(frame.search,decoded_pages=result.search.decoded_pages)
                self.assertEqual(replace(frame,search=exact),result)
            return result
        r=search(core)
        self.assertEqual(r.status,"candidate_only");self.assertEqual(r.search.candidate,key)
        self.assertFalse(r.execution_permitted or r.search.execution_permitted)
        self.assertFalse(decode(r.wire())["execution_permitted"])
        frozen=ExperienceCore.restore(core.snapshot())
        original=fixture.w.states["held-0"]
        # Add a new independently witnessed object with the same geometry.
        pins=core.revise(tuple(report("fresh",g,"new-subject",original) for g in ("red","blue")),
                         expected_digest=core.digest())
        tie=search(core);self.assertEqual(tie.status,"ambiguous");self.assertIsNone(tie.search.candidate)
        # Identical witnessed cues provide no discriminating extra facet.
        equal,hint=core.search_with_hint(HOME,"sense","agent","patient",cue,view,2**64-1)
        self.assertEqual(equal.status,"ambiguous")
        self.assertIsNone(hint)
        # Recollect original source's distinct values; no classification/retrieval weights change.
        new=fixture.w.states["held-2"]
        core.revise(tuple(report("obs-held-0",g,"held-0",new,1) for g in ("red","blue")),
                    expected_digest=core.digest())
        shifted=search(core)
        self.assertEqual(shifted.status,"candidate_only")
        self.assertEqual(shifted.search.candidate[5],"new-subject")
        self.assertEqual(shifted.atlas,r.atlas)
        self.assertEqual(shifted.navigation,r.navigation)
        self.assertNotEqual(shifted.generation,r.generation)
        self.assertEqual(search(frozen),r)
        core.revise(revocations=(pins[0].receipt,),expected_digest=core.digest())
        after=search(core)
        self.assertNotIn("new-subject",[h.address[5] for h in after.search.hits])
        # OOD view can't supply fact or candidate.
        far=core.search(HOME,"sense","agent","patient",cue,[1000.]*64)
        self.assertEqual(far.status,"unknown");self.assertIsNone(far.search)

        blocked,hint=core.search_with_hint(HOME,"sense","agent","patient",cue,[1000.]*64,2**64-1)
        self.assertEqual(blocked,far)
        self.assertIsNone(hint)
        with self.assertRaises(ValueError):
            core.search_with_hint(HOME,"sense","agent","patient",cue,view,2**64)
        with self.assertRaises(ValueError):
            core.search(HOME,"sense","agent","patient",cue,view,adaptive_bound=True)

    def test_paired_64d_sources_and_revocation(self):
        from .adaptive_joint import paired_run
        r=paired_run(9803,(256,))
        self.assertEqual(r["seen"],152)
        self.assertEqual((r["ood"],r["revoked"]),("unknown","stale_navigation"))
        self.assertGreater(r["statuses"].get("correct",0),0)
        self.assertLessEqual(set(r["statuses"]),{"correct","ambiguous"})
        self.assertTrue(all(row["exact"] for row in r["rows"]))
        self.assertTrue(any(row["adaptive"]<row["full"] for row in r["rows"]))
