import unittest
from dataclasses import replace
from hashlib import sha256
import numpy as np
from experiments.knowledge_core_unification.global_merge.experience_core import Experience,ExperienceCore
from experiments.knowledge_core_unification.hkb.bound_world import HOME,PATHS,calibration,world,paired,report,target,read_packet
from experiments.knowledge_core_unification.hkb.contract import decode,encode,LABELS
from experiments.knowledge_core_unification.hkb.trajectory import freeze
from experiments.knowledge_core_unification.hkb.superposition import Memory
from experiments.knowledge_core_unification.global_merge.unified_read import read as public_read
from experiments.knowledge_core_unification.hmce.vsa2_projector.morph_benchmark import Stream

class ExperienceCoreTests(unittest.TestCase):
    def setup_world(self,seed):
        self.w=world(seed,4,reserved=("chart-source","new-subject"))
        self.core=ExperienceCore(self.w.body,"shared-experience",scope=HOME[0])
        self.s=Stream(seed);self.s.context=HOME[1]
        cal,self.maps,_=calibration(seed)
        self.theta=freeze(cal,HOME,("a","b"));self.path=PATHS[0]
    def cohort(self):
        def qualify(rows):
            out=[]
            for w in rows:
                packet=paired("chart-"+w.group,w.group,"fit","chart-source","sense","sensor",{}, {})
                out.append(Experience(packet,self.s.sensor,w.point))
            return tuple(out)
        return (qualify(self.s.samples(0,72)),qualify(self.s.samples(0,32)),qualify(self.s.samples(4,48)))
    def expected(self,frame,state):
        self.assertEqual(frame.status,"inferred")
        result=dict(decode(frame.trajectory)["inferred"])
        truth=target(state,self.path,self.maps)
        self.assertEqual(set(result),{LABELS[i] for i in truth})
        for i,p in truth.items():
            np.testing.assert_allclose(result[LABELS[i]],p,atol=1e-10,rtol=0)
    def test_shared_source_acquisition_and_frozen_theta_recurrent_update(self):
        for seed in (9521,9533):
            with self.subTest(seed=seed):
                self.setup_world(seed)
                core=self.core;q=self.w.queries["held-0"];view=self.s.samples(0,1)[0].point
                before=core.read(q,view,self.theta,self.path)
                self.assertEqual(before.status,"unknown")
                self.assertEqual(decode(before.navigation)["read"]["facts"]["evidence"]["status"],"observed")
                initial=core.snapshot();cohort=self.cohort()
                result=core.acquire(HOME[1],self.s.sensor,*cohort,expected_digest=core.digest())
                self.assertTrue(result["geometry_changed"]);self.assertEqual(result["fact_writes"],152)
                self.assertNotEqual(core.snapshot(),initial)
                self.expected(core.read(q,view,self.theta,self.path),self.w.states["held-0"])
                frozen=ExperienceCore.restore(core.snapshot())
                prior=core.read(q,view,self.theta,self.path)
                catalog,body=core.views()
                self.assertEqual(prior,public_read(Memory.acquire(body,("sense",)),self.theta,q,catalog,view,self.path))
                new=self.w.states["held-2"]
                for i,g in enumerate(("red","blue")):
                    core.revise((report("obs-held-0",g,"held-0",new,1),),expected_digest=core.digest())
                    frame=core.read(q,view,self.theta,self.path)
                    self.assertEqual(frame.status,("disputed_field","inferred")[i])
                self.expected(frame,new)
                catalog,body=core.views()
                self.assertEqual(frame,public_read(Memory.acquire(body,("sense",)),self.theta,q,catalog,view,self.path))
                self.assertEqual(prior.atlas,frame.atlas)
                self.assertEqual(prior.theta,frame.theta)
                self.assertNotEqual(prior.memory,frame.memory)
                self.assertEqual(frozen.read(q,view,self.theta,self.path),prior)
                # Previously unknown subject acquires new witnessed state without retraining.
                query=read_packet("new-subject")
                self.assertEqual(core.read(query,view,self.theta,self.path).status,"unknown")
                core.revise(tuple(report("fresh",g,"new-subject",new) for g in ("red","blue")),
                            expected_digest=core.digest())
                self.expected(core.read(query,view,self.theta,self.path),new)
                # An exact training source is revoked; chart stays archived, no longer serves trajectory.
                _,body=core.views()
                pin=body._active[decode(cohort[0][0].packet)["source"]][0]
                from experiments.knowledge_core_unification.hkb.body import _receipt
                core.revise(revocations=(_receipt(pin),),expected_digest=core.digest())
                denied=core.read(q,view,self.theta,self.path)
                self.assertEqual(denied.status,"stale_navigation");self.assertIsNone(denied.trajectory)
                self.assertEqual(decode(denied.navigation)["read"]["facts"]["evidence"]["status"],"observed")
                self.assertEqual(ExperienceCore.restore(core.snapshot()).snapshot(),core.snapshot())
                # Fresh independent source cohort repairs the active geometry only.
                catalog,_=core.views();old_ref,=catalog.active()
                prior_chart=catalog.chart(old_ref)
                fixed=core.acquire(HOME[1],self.s.sensor,*self.cohort(),operation="refine",
                                   ref=old_ref,expected_digest=core.digest())
                self.assertTrue(fixed["geometry_changed"])
                catalog,_=core.views();new_ref,=catalog.active()
                self.assertEqual(new_ref.space,old_ref.space);self.assertEqual(new_ref.version,old_ref.version+1)
                self.assertEqual(catalog.chart(old_ref),prior_chart)
                self.expected(core.read(q,view,self.theta,self.path),new)
                # Same context name and numerical cue in another scope never
                # inherits a current chart's authority or trajectory.
                other=("other",HOME[1],HOME[2])
                core.revise(tuple(report("foreign",g,"new-subject",new,place=other)
                                  for g in ("red","blue")),expected_digest=core.digest())
                f=core.read(read_packet("new-subject",place=other),view,self.theta,self.path)
                self.assertEqual(f.status,"wrong_scope_navigation")
                self.assertIsNone(f.trajectory)
                self.assertEqual(decode(f.navigation)["read"]["facts"]["evidence"]["status"],"observed")
    def test_atomic_reject_and_fact_only(self):
        self.setup_world(9547)
        c=self.core;parts=self.cohort()
        before=c.snapshot();old=c.digest()
        # A duplicate in the last part fails after many staged HKB writes.
        last=parts[2]+(parts[0][0],)
        with self.assertRaises(ValueError):
            c.acquire(HOME[1],self.s.sensor,parts[0],parts[1],last,expected_digest=old)
        self.assertEqual(c.snapshot(),before)
        # Insufficient geometry support does not suppress externally witnessed facts.
        r=c.acquire(HOME[1],self.s.sensor,parts[0][:1],(),(),expected_digest=old)
        self.assertEqual(r["status"],"fact_only");self.assertEqual(r["fact_writes"],1)
        self.assertFalse(r["geometry_changed"]);self.assertNotEqual(c.snapshot(),before)
        with self.assertRaises(ValueError):
            c.acquire(HOME[1],self.s.sensor,*parts,expected_digest=old)
        # Exact source packet, reprojected or renamed sensor, is not a second geometry vote.
        # The already written packet is a valid HKB replay in a successful later cohort.
        r=c.acquire(HOME[1],self.s.sensor,*parts,expected_digest=c.digest())
        self.assertEqual(r["fact_writes"],151);self.assertTrue(r["geometry_changed"])
        prior=c.snapshot()
        with self.assertRaises(ValueError):
            c.acquire(HOME[1],self.s.sensor,*parts,expected_digest=c.digest())
        self.assertEqual(c.snapshot(),prior)
