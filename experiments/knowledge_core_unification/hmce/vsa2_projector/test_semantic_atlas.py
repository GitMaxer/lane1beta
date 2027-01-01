"""Contract tests for the independently mutable catalog, not native activation."""
import json
import unittest
from dataclasses import replace
import numpy as np
from experiments.knowledge_core_unification.hmce.vsa2_projector.semantic_atlas import (
    Catalog, Observation, Refused, Ref, D, Policy, _sha)
from experiments.knowledge_core_unification.hmce.vsa2_projector.atlas_benchmark import World, counterfactual, composition


class AtlasContract(unittest.TestCase):
    def setUp(self):
        self.w=World(617)
        self.c=Catalog("contract")
        w=self.w
        self.r=self.c.birth(w.ctx,w.obs(w.x(0,128)),w.obs(w.x(0,48)),w.obs(w.x(4,48)),anchors=(4,9))

    def test_exact_budget_exhaustion_refuses(self):
        # Ellipsoids separated across a narrow axis but with overlapping
        # circumscribed spheres. Coarse ambiguity cannot force a guessed winner.
        rg=np.random.default_rng(744); w=self.w
        c=Catalog("bounded",Policy(max_exact=1,min_fit=24,min_cal=12,min_negative=12,
                                   radius_factors=(1.,1.5,2.,3.)))
        def sample(k,n):
            x=rg.normal(0,.015,(n,D)); x[:,0]=rg.normal(0,3,n); x[:,1]+=3*k
            return x
        a=c.birth(w.ctx,w.obs(sample(0,128)),w.obs(sample(0,32)),w.obs(sample(1,32)))
        b=c.birth(w.ctx,w.obs(sample(1,128)),w.obs(sample(1,32)),w.obs(sample(0,32)))
        query=np.zeros(D)
        self.assertLess(c.chart(a).score(query),1)
        self.assertGreater(c.chart(b).score(query),1)
        route=c.route(query,w.ctx)
        self.assertEqual(route.status,"compute_budget_exhausted")
        self.assertEqual(route.candidates,())
        self.assertIsNone(route.total_in_support)
        self.assertEqual(route.unexamined,2)

    def test_invertible_learned_geometry(self):
        ch=self.c.chart(self.r); x=self.w.x(0,1)[0]
        np.testing.assert_allclose(ch.decode(ch.encode(x)),x,atol=1e-12,rtol=0)
        self.assertGreater(np.std(ch.scale),0)
        self.assertEqual(len(ch.encode(x)),64)
        self.assertEqual(ch.anchors,(4,9))

    def test_fixed_width_sparse_candidate(self):
        w=self.w; route=self.c.route(w.centers[0],w.ctx,budget=1)
        wire=self.c.wire(route)
        self.assertEqual(wire["authority"],"candidate_only")
        self.assertEqual(wire["status"],"routed")
        self.assertEqual(len(wire["active"][0]["coordinates64"]),D)
        self.assertEqual(wire["active"][0]["space_id"],self.r.space)
        self.assertEqual(wire["active"][0]["geometry_version"],1)
        self.assertEqual(self.c.route(w.centers[0],"wrong").status,"unknown")
        with self.assertRaises(ValueError): self.c.route(w.centers[0],w.ctx,budget=5)

    def test_refine_preserves_original_address(self):
        w=self.w;c=self.c
        address=c.pin(self.r,w.obs(w.x(0,1))[0]); before=c.resolve(address)
        new=c.refine(self.r,w.obs(w.x(0,128)),w.obs(w.x(0,48)),w.obs(w.x(4,48)))
        self.assertEqual(new,Ref(self.r.space,2))
        self.assertEqual(c.resolve(address),before)
        v=c.transport(address,new)
        self.assertEqual(v.original,address)
        self.assertLess(v.reconstruction_error,1e-12)
        self.assertNotEqual(c.chart(new).basis,c.chart(self.r).basis)
        self.assertEqual(c.active(),(new,))

    def test_no_inferred_write(self):
        w=self.w;c=self.c; sha=c.digest()
        with self.assertRaises(Refused):
            c.refine(self.r,w.obs(w.x(0,128),origin="inferred"),w.obs(w.x(0,48)),w.obs(w.x(4,48)))
        with self.assertRaises(Refused): c.pin(self.r,w.obs(w.x(0,1),origin="inferred")[0])
        self.assertEqual(c.digest(),sha)

    def test_duplicate_group_atomic(self):
        w=self.w;c=self.c;sha=c.digest()
        fit=w.obs(w.x(2,128)); cal=w.obs(w.x(2,48))
        cal[0]=replace(cal[0],group=fit[0].group)
        with self.assertRaises(Refused): c.birth(w.ctx,fit,cal,w.obs(w.x(0,48)))
        self.assertEqual(c.digest(),sha)

    def test_identical_feature_atomic(self):
        w=self.w;c=self.c;sha=c.digest()
        fit=w.obs(w.x(2,128));cal=w.obs(w.x(2,48))
        cal[0]=replace(cal[0],point=fit[0].point)
        with self.assertRaises(Refused):c.birth(w.ctx,fit,cal,w.obs(w.x(0,48)))
        self.assertEqual(c.digest(),sha)

    def test_redundant_birth_refused(self):
        w=self.w;c=self.c;sha=c.digest()
        with self.assertRaises(Refused):
            c.birth(w.ctx,w.obs(w.x(0,128)),w.obs(w.x(0,48)),w.obs(w.x(4,48)))
        self.assertEqual(c.digest(),sha)
        new=c.birth(w.ctx,w.obs(w.x(1,128)),w.obs(w.x(1,48)),w.obs(w.x(0,48)))
        self.assertEqual(new.space,self.r.space+1)

    def test_unimodal_split_refused(self):
        w=self.w;c=self.c;sha=c.digest()
        with self.assertRaises(Refused):
            c.split(self.r,w.obs(w.x(0,256)),w.obs(w.x(0,96)),w.obs(w.x(4,48)))
        self.assertEqual(c.digest(),sha)

    def test_split_history_retention_and_staging(self):
        w=self.w;c=self.c
        def both(n):return np.concatenate((w.x(1,n),w.x(2,n)))
        source=c.birth(w.ctx,w.obs(both(128)),w.obs(both(48)),w.obs(w.x(4,48)))
        address=c.pin(source,w.obs(w.centers[1:2])[0]); before=c.resolve(address)
        draft=c.fork()
        children,diag=draft.split(source,w.obs(both(192)),w.obs(both(64)),w.obs(w.x(4,48)))
        self.assertIn(source,c.active());self.assertNotIn(source,draft.active())
        self.assertEqual(draft.resolve(address),before)
        self.assertEqual(len(children),2)
        self.assertGreater(diag["held_distortion_gain"],.55)
        self.assertEqual(draft.snapshot(),Catalog.restore(draft.snapshot()).snapshot())

    def test_adaptive_sidecar_retains_microzone_lane(self):
        from experiments.knowledge_core_unification.hmce.vsa2_projector.bridge import adaptive_navigation
        from experiments.knowledge_core_unification.hmce.vsa2_projector.test_bridges import proposal
        c=self.c;w=self.w; before=c.digest()
        frame=adaptive_navigation(c,w.centers[0],w.ctx,proposal=proposal())
        self.assertEqual(frame["authority"],"candidate_only")
        self.assertEqual(frame["typing"]["micro"]["metaphor"],[.5,0,.5])
        self.assertEqual(frame["semantic_spaces"]["active"][0]["space_id"],self.r.space)
        self.assertEqual(frame["typing"]["schema_sha"],frame["semantic_spaces"]["anchor_schema_sha"])
        self.assertEqual(c.digest(),before)

    def test_foreign_catalog_and_unrelated_transport_refused(self):
        w=self.w;c=self.c;address=c.pin(self.r,w.obs(w.x(0,1))[0])
        other=c.birth(w.ctx,w.obs(w.x(2,128)),w.obs(w.x(2,48)),w.obs(w.x(0,48)))
        with self.assertRaises(Refused): c.transport(address,other)
        with self.assertRaises(ValueError): Catalog("foreign").resolve(address)

    def test_stale_fork_and_wire_stability(self):
        w=self.w;c=self.c
        original=c.digest(); draft=c.fork(); stale=c.fork()
        route=c.route(w.centers[0],w.ctx); before=c.wire(route)
        t=lambda x:x@w.q0
        draft.learn_link(self.r,"x",w.pairs(w.x(0,192),t),w.pairs(w.x(0,48),t))
        self.assertEqual(c.digest(),original)
        c.publish(draft,expected_digest=original)
        self.assertEqual(c.wire(route),before)
        self.assertEqual(len(c.wire(c.route(w.centers[0],w.ctx))["active"][0]["relations"]),1)
        after=c.digest()
        with self.assertRaises(Refused):c.publish(stale,expected_digest=original)
        self.assertEqual(c.digest(),after)

    def test_protected_publication_refuses_coverage_loss(self):
        w=self.w;c=self.c;t=lambda x:x@w.q0
        lid=c.learn_link(self.r,"x",w.pairs(w.x(0,192),t),w.pairs(w.x(0,48),t))
        protected=[(w.obs(w.centers[0:1])[0],("x",))]
        digest=c.digest();draft=c.fork()
        new=draft.refine(self.r,w.obs(w.x(0,128)),w.obs(w.x(0,48)),w.obs(w.x(4,48)))
        with self.assertRaises(Refused):
            c.publish(draft,expected_digest=digest,protected_reads=protected)
        self.assertEqual(c.digest(),digest)
        draft.carry_link(lid,new,w.pairs(w.x(0,64),t))
        old_content=c.infer(protected[0][0].point,w.ctx,("x",))["point"]
        c.publish(draft,expected_digest=digest,protected_reads=protected)
        self.assertEqual(c.infer(protected[0][0].point,w.ctx,("x",))["point"],old_content)

    def test_refine_cannot_jump_to_unrelated_space(self):
        w=self.w;c=self.c;original=c.digest()
        with self.assertRaises(Refused):
            c.refine(self.r,w.obs(w.x(2,128)),w.obs(w.x(2,48)),w.obs(w.x(4,48)))
        self.assertEqual(c.digest(),original)

    def test_snapshot_tampering(self):
        c=self.c; b=c.snapshot(); self.assertEqual(Catalog.restore(b).digest(),c.digest())
        data=json.loads(b);data["payload"]["next_space"]+=1
        with self.assertRaises(ValueError):Catalog.restore(json.dumps(data))
        data["sha256"]=_sha(data["payload"])
        with self.assertRaises(ValueError):Catalog.restore(json.dumps(data))

    def test_historical_read_survives_revision(self):
        w=self.w;c=self.c;role="x";t=lambda x:x@w.q0
        lid=c.learn_link(self.r,role,w.pairs(w.x(0,192),t),w.pairs(w.x(0,48),t))
        address=c.pin(self.r,w.obs(w.x(0,1))[0]); before=c.infer_pinned(address,role)
        new=c.refine(self.r,w.obs(w.x(0,128)),w.obs(w.x(0,48)),w.obs(w.x(4,48)))
        self.assertEqual(c.infer_pinned(address,role),before)
        self.assertEqual(c.infer(w.centers[0],w.ctx,(role,))["status"],"unqualified_link")
        inherited=c.carry_link(lid,new,w.pairs(w.x(0,64),t))
        self.assertEqual(c.link(inherited).rotation,c.link(lid).rotation)
        self.assertEqual(c.infer(w.centers[0],w.ctx,(role,))["status"],"inferred")
        self.assertEqual(c.infer_pinned(address,role),before)

    def test_frozen_theta_counterfactual(self):
        a=counterfactual(618,.008)
        self.assertTrue(a["theta_unchanged"])
        self.assertTrue(a["state_changed"])
        self.assertEqual(a["protected_output_bitwise_equal"],64)
        self.assertEqual(a["old_address_resolve_bitwise_equal"],a["old_address_n"])
        self.assertEqual(a["historical_link_read_equal"],a["old_address_n"])
        self.assertEqual(a["frozen_M_B"]["correct"],0)
        self.assertGreater(a["after_B"]["correct"],60)
        self.assertTrue(a["sham_digest_unchanged"])

    def test_composed_distributed_relation(self):
        a=composition(618,.008)
        self.assertGreater(a["held_composed"]["correct"],120)
        self.assertEqual(a["held_single_step_control"]["correct"],0)
        self.assertEqual(a["reverse_order_inferred"],0)
        self.assertTrue(a["shuffle_fit_refused"])
        self.assertTrue(a["shuffle_digest_unchanged"])


if __name__=="__main__":
    unittest.main()
