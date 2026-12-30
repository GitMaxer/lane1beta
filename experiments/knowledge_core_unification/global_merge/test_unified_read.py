"""Matched detached A->B read and mutable knowledge counterfactual, no native ticks."""
import unittest
import numpy as np
from experiments.knowledge_core_unification.hkb.bound_world import HOME,PATHS,calibration,world,report,target
from experiments.knowledge_core_unification.hkb.body import KnowledgeBody
from experiments.knowledge_core_unification.hkb.contract import decode,LABELS
from experiments.knowledge_core_unification.hkb.superposition import Memory
from experiments.knowledge_core_unification.hkb.trajectory import freeze
from experiments.knowledge_core_unification.hmce.vsa2_projector.atlas_benchmark import World
from experiments.knowledge_core_unification.hmce.vsa2_projector.semantic_atlas import Catalog
from experiments.knowledge_core_unification.global_merge.unified_read import read,current

class UnifiedReadTests(unittest.TestCase):
    def test_fixed_query_and_frozen_operators_changed_memory(self):
        for seed in (9421,9439):
            with self.subTest(seed=seed):
                s=World(seed);s.ctx=HOME[1];a=Catalog("unified-test")
                a.birth(s.ctx,s.obs(s.x(0,128)),s.obs(s.x(0,48)),s.obs(s.x(4,48)))
                w=world(seed,4);b=w.body;q=w.queries["held-0"];protected=w.queries["held-1"]
                view=s.x(0,1)[0];m=Memory.acquire(b,("sense",),seed=seed)
                cal,maps,_=calibration(seed);theta=freeze(cal,HOME,("a","b"));path=PATHS[0]
                before=read(m,theta,q,a,view,path)
                self.assertEqual(before.status,"inferred")
                self.assertTrue(current(m,theta,q,a,view,path,before))
                protected_before=read(m,theta,protected,a,view,path)
                frozen=Memory.acquire(KnowledgeBody.loads(b.dumps()),("sense",),seed=seed)
                old_route=decode(before.navigation)["candidate"]
                old_result=decode(before.trajectory)
                def correct(frame, state):
                    truth=target(state,path,maps)
                    result=dict(decode(frame.trajectory)["inferred"])
                    self.assertEqual(set(result),{LABELS[i] for i in truth})
                    for i,p in truth.items():
                        np.testing.assert_allclose(result[LABELS[i]],p,atol=1e-10,rtol=0)
                correct(before,w.states["held-0"])
                frozen_frame=read(frozen,theta,q,a,view,path)
                for i,g in enumerate(("red","blue")):
                    b.write(report("obs-held-0",g,"held-0",w.states["held-2"],1),expected_prior=0)
                    self.assertFalse(current(m,theta,q,a,view,path,before))
                    self.assertEqual(read(m,theta,q,a,view,path).status,"stale")
                    m=m.refresh()
                    interim=read(m,theta,q,a,view,path)
                    self.assertEqual(interim.status,("disputed_field","inferred")[i])
                self.assertEqual(interim.theta,before.theta)
                self.assertEqual(interim.atlas,before.atlas)
                self.assertNotEqual(interim.memory,before.memory)
                self.assertEqual(decode(interim.navigation)["candidate"],old_route)
                self.assertNotEqual(decode(interim.trajectory)["inferred"],old_result["inferred"])
                correct(interim,w.states["held-2"])
                self.assertEqual(read(frozen,theta,q,a,view,path),frozen_frame)
                protected_after=read(m,theta,protected,a,view,path)
                # A page may be rebuilt after B changes. Exact factual identity
                # and support survive; numeric decode uses the donor's 1e-10 tolerance.
                a0,a1=decode(protected_before.trajectory),decode(protected_after.trajectory)
                self.assertEqual(a0["facts"],a1["facts"])
                for key in ("recovered","inferred"):
                    x,y=a0[key],a1[key]
                    if key=="recovered": x,y=x["rows"],y["rows"]
                    self.assertEqual([r[:-1] for r in x],[r[:-1] for r in y])
                    np.testing.assert_allclose([r[-1] for r in x],[r[-1] for r in y],atol=1e-10,rtol=0)
                # Navigation failure cannot fabricate or change the witnessed lane.
                out=read(m,theta,q,a,np.full(64,1000.),path)
                self.assertEqual(out.status,"unknown")
                self.assertIsNone(out.trajectory)
                self.assertEqual(decode(out.navigation)["read"]["facts"],decode(interim.navigation)["read"]["facts"])
                self.assertFalse(decode(interim.wire())["execution_permitted"])
