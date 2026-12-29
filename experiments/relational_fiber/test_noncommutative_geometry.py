"""RFC-04 independent operator, direction, transport and ring-fence invariants."""
from dataclasses import replace
import unittest
import numpy as np

from connectome import RelationalFiberConnectome
from contextual_manifolds import LowRankMetric,Chart,MetricView
from emergent_roles import PredictiveGeometry,RoleBank,role_index
from role_audit import generate,flatten
from noncommutative_geometry import (MetricFrame,LowRankOperator,Transitions,TransportBank,
    Hop,Checkpoint,execute_route,rank_endpoint,compile_path,commutator_norm,discover_cycles,
    transport_frames,factorized_fiber_step)
from transport_audit import hidden_family,transitions,group,orbit,true_path,SPACE,DIM


class TransportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.matrices,cls.u=hidden_family(17)
        cls.frame=MetricFrame.identity(DIM,SPACE)
        cls.train=[transitions(m,r,600,27+j,f"u4:train:{r}",cls.frame,cls.frame)
                   for j,(r,m) in enumerate(cls.matrices.items())]
        cls.cal=[transitions(m,r,260,37+j,f"u4:cal:{r}",cls.frame,cls.frame)
                 for j,(r,m) in enumerate(cls.matrices.items())]
        cls.base=TransportBank.learn(cls.train[:2],cls.cal[:2],max_rank=5)
        cls.bank=cls.base.extend(cls.train[2:],cls.cal[2:])
        cls.index,cls.points=orbit(1717,cls.u,group(),"u4:world")
        cls.x=cls.points[0]
        # Nonorthogonal active directions in a mixture of two RFC-03 charts.
        a=np.eye(DIM)[:,:2]
        b=np.column_stack(((np.eye(DIM)[:,0]+np.eye(DIM)[:,2])/np.sqrt(2),
                           np.eye(DIM)[:,3]))
        c1=Chart("c1",np.array([-1.,0.]),LowRankMetric(a,np.array([2.,-.5])),100,50,.2)
        c2=Chart("c2",np.array([1.,0.]),LowRankMetric(b,np.array([3.,1.])),100,50,.2)
        cls.view1=MetricView((c1,),(1.,),1.,0.,"test-rfc03")
        cls.view2=MetricView((c1,c2),(.35,.65),.9,0.,"test-rfc03")
        cls.f1=MetricFrame.from_view(cls.view1,SPACE)
        cls.f2=MetricFrame.from_view(cls.view2,SPACE)

    def test_learned_modes_and_rank(self):
        for r in ("A","B"):
            op=self.bank.model(r).operator
            self.assertEqual(op.mode,"isometry")
            self.assertEqual(op.rank,2)
            np.testing.assert_allclose(op.dense().T@op.dense(),np.eye(DIM),atol=1e-9)
        d=self.bank.model("D").operator
        self.assertEqual(d.mode,"dissipative")
        self.assertEqual(d.rank,2)
        self.assertLess(np.linalg.svd(d.core,compute_uv=False).min(),.01)

    def test_low_rank_apply_dense_equivalence(self):
        for m in self.bank.models:
            np.testing.assert_allclose(m.operator.apply(self.points),
                                       self.points@m.operator.dense(),atol=1e-11)

    def test_noncommutator_and_order(self):
        a,b=self.bank.model("A").operator,self.bank.model("B").operator
        self.assertGreater(commutator_norm(a,b),1.)
        self.assertAlmostEqual(commutator_norm(a,b),np.linalg.norm(a.dense()@b.dense()-b.dense()@a.dense()),places=9)
        ab=execute_route(self.bank,self.x,self.frame,[Hop("A",self.frame),Hop("B",self.frame)])
        ba=execute_route(self.bank,self.x,self.frame,[Hop("B",self.frame),Hop("A",self.frame)])
        self.assertGreater(np.linalg.norm(ab.local-ba.local),.01)
        self.assertEqual([h.relation for h in ab.receipts],["A","B"])

    def test_new_graph_endpoint_and_unchanged_anchors(self):
        digest=self.index.anchor_digest()
        seq=["A","B","A","B","A"]
        target=int(np.argmin(np.linalg.norm(self.points-true_path(self.matrices,self.x,seq),axis=1)))
        p=execute_route(self.bank,self.x,self.frame,[Hop(r,self.frame) for r in seq])
        hit=rank_endpoint(self.index,p,self.frame,self.index.ids,require_margin=False)
        self.assertEqual(hit.destination,self.index.ids[target])
        self.assertEqual(hit.status,"geometric_candidate")
        self.assertEqual(self.index.exact("none",[("entity",hit.destination)]),())
        self.assertEqual(digest,self.index.anchor_digest())

    def test_no_invented_inverse_or_unknown_operator(self):
        p=execute_route(self.bank,self.x,self.frame,[Hop("A",self.frame),Hop("A_inverse",self.frame)])
        self.assertIsNone(p.local)
        self.assertEqual(p.reason,"unsupported_relation")
        self.assertEqual(p.macs,0)
        self.assertIsNone(compile_path(self.bank,["A_inverse"]))

    def test_dissipative_nonexpansion(self):
        op=self.bank.model("D").operator
        p=op.apply(self.points)
        self.assertTrue(np.all(np.linalg.norm(p,axis=1)<=np.linalg.norm(self.points,axis=1)+1e-9))
        self.assertLess(np.linalg.norm(op.apply(self.u[:,0])),.01)
        self.assertIsNone(self.bank.model("D_inverse"))

    def test_long_rotation_norm(self):
        p=execute_route(self.bank,self.x,self.frame,[Hop("A",self.frame),Hop("B",self.frame)]*300,
                        max_steps=600,max_error=100.)
        self.assertIsNotNone(p.local)
        self.assertAlmostEqual(np.linalg.norm(self.x),np.linalg.norm(p.canonical),places=10)

    def test_compiled_path_equivalence_and_cost(self):
        seq=["A","B","D","B"]*16
        cp=compile_path(self.bank,seq,max_rank=9)
        self.assertIsNotNone(cp)
        p=execute_route(self.bank,self.x,self.frame,[Hop(r,self.frame) for r in seq],max_error=10.)
        np.testing.assert_allclose(cp.operator.apply(self.x),p.local,atol=1e-10)
        self.assertLess(cp.operator.macs,cp.sequential_macs)
        self.assertEqual(cp.snapshot,self.bank.snapshot)
        self.assertIsNone(compile_path(self.bank,seq,max_rank=1))
        self.assertIsNone(compile_path(self.bank,seq,max_steps=10))

    def test_cycle_hypotheses_not_aliases(self):
        cycles=discover_cycles(self.bank,["A","B"],max_depth=4,max_words=32,tolerance=.01)
        words={c.relations for c in cycles}
        self.assertIn(("A",)*4,words);self.assertIn(("B",)*4,words)
        self.assertNotIn(("A","B"),words)
        self.assertTrue(all(c.status=="geometric_candidate" for c in cycles))
        self.assertEqual(discover_cycles(self.bank,["A_inverse"]),())

    def test_frame_low_rank_root_matches_dense_metric(self):
        np.testing.assert_allclose(self.f2.dense(),self.view2.dense(),atol=1e-10)
        canon=self.f2.canonical(self.points)
        np.testing.assert_allclose(np.sum(canon**2,axis=1),self.view2.squared(self.points),atol=1e-10)
        np.testing.assert_allclose(self.f2.local(canon),self.points,atol=1e-10)

    def test_frame_transport_isometry_and_pure_chain(self):
        x=self.points[:6]
        y=transport_frames(x,self.f1,self.f2)
        np.testing.assert_allclose(self.view1.squared(x),self.view2.squared(y),atol=1e-10)
        back=transport_frames(y,self.f2,self.f1)
        np.testing.assert_allclose(back,x,atol=1e-10)

    def test_context_switch_route_fusion(self):
        hops=[Hop("A",self.f2),Hop("B",self.f1),Hop("D",self.f2)]
        a=self.x.copy();frame=self.f1
        for h in hops:
            a=h.target_frame.local(self.bank.model(h.relation).operator.apply(frame.canonical(a)))
            frame=h.target_frame
        p=execute_route(self.bank,self.x,self.f1,hops)
        np.testing.assert_allclose(p.local,a,atol=1e-10)
        self.assertEqual(p.macs,self.f1.macs+self.f2.macs+
                         sum(self.bank.model(h.relation).operator.macs for h in hops))

    def test_unknown_context_incompatible_space_and_retrieval_frame(self):
        self.assertEqual(execute_route(self.bank,self.x,self.frame,[Hop("A",None)]).reason,"unknown_context")
        other=MetricFrame.identity(DIM,"another-space")
        self.assertEqual(execute_route(self.bank,self.x,other,[Hop("A",other)]).reason,
                         "incompatible_coordinate_lineage")
        p=execute_route(self.bank,self.x,self.frame,[Hop("A",self.frame)])
        self.assertEqual(rank_endpoint(self.index,p,self.f2,self.index.ids).reason,"frame_mismatch")

    def test_budget_fail_closed(self):
        h=[Hop("A",self.frame)]*8
        self.assertEqual(execute_route(self.bank,self.x,self.frame,h,max_steps=2).reason,"step_budget")
        self.assertEqual(execute_route(self.bank,self.x,self.frame,h,max_macs=1).reason,"compute_budget")
        self.assertEqual(execute_route(self.bank,self.x,self.frame,h,max_error=1e-7).reason,"uncertainty_budget")
        self.assertIsNone(execute_route(self.bank,self.x,self.frame,h,max_error=1e-7).local)

    def test_observed_checkpoint_resets_radius_without_final_answer(self):
        seq=["A","B","A","B","A","B","B","A"]
        mid=true_path(self.matrices,self.x,seq[:4])
        c=Checkpoint(4,"fresh:observation","synthetic-measurement",self.frame,mid,.002)
        p=execute_route(self.bank,self.x,self.frame,[Hop(r,self.frame) for r in seq],checkpoints=[c])
        q=execute_route(self.bank,self.x,self.frame,[Hop(r,self.frame) for r in seq])
        self.assertIsNotNone(p.local)
        self.assertLess(p.error_radius,q.error_radius)
        self.assertEqual(p.receipts[3].observation_event,c.event_id)
        self.assertAlmostEqual(p.receipts[3].error_radius,.002)
        self.assertIsNone(p.receipts[-1].observation_event)

    def test_checkpoint_conflict_invalid_provenance(self):
        hops=[Hop("A",self.frame),Hop("B",self.frame)]
        bad=Checkpoint(1,"bad:observation","synthetic",self.frame,-self.x,.001)
        self.assertEqual(execute_route(self.bank,self.x,self.frame,hops,checkpoints=[bad]).reason,"observation_conflict")
        final=replace(bad,step=2)
        self.assertEqual(execute_route(self.bank,self.x,self.frame,hops,checkpoints=[final]).reason,
                         "invalid_observation_provenance")
        repeated=replace(bad,event_id=self.train[0].events[0])
        self.assertEqual(execute_route(self.bank,self.x,self.frame,hops,checkpoints=[repeated]).reason,
                         "invalid_observation_provenance")
        wrong_frame=replace(bad,frame=self.f1)
        self.assertEqual(execute_route(self.bank,self.x,self.frame,hops,checkpoints=[wrong_frame]).reason,
                         "observation_frame_or_budget")

    def test_duplicate_anchor_collision_abstains(self):
        p=execute_route(self.bank,self.x,self.frame,[Hop("A",self.frame)])
        idx=RelationalFiberConnectome({"one":p.local,"two":p.local},("entity",))
        self.assertEqual(rank_endpoint(idx,p,self.frame,idx.ids,require_margin=False).reason,"coordinate_collision")
        self.assertEqual(rank_endpoint(idx,p,self.frame,["one"]).reason,"no_competing_candidate")

    def test_birth_preserves_prior_snapshot_and_support(self):
        self.assertEqual(self.bank.version,self.base.version+1)
        self.assertIsNone(self.base.model("D"))
        for a,b in zip(self.base.models,self.bank.models):self.assertIs(a,b)
        self.assertIs(self.bank.extend(self.train[2:],self.cal[2:]),self.bank)
        maxed=replace(self.base,max_relations=2)
        self.assertIs(maxed.extend(self.train[2:],self.cal[2:]),maxed)

    def test_random_relation_and_overlap_rejected(self):
        a=transitions(np.eye(DIM),"random",600,101,"u4:nullt",self.frame,self.frame,random_target=True)
        b=transitions(np.eye(DIM),"random",260,102,"u4:nullc",self.frame,self.frame,random_target=True)
        self.assertIs(self.bank.extend([a],[b]),self.bank)
        with self.assertRaisesRegex(ValueError,"disjoint"):
            TransportBank.learn(self.train,self.train)

    def test_bad_operator_and_immutable_factors(self):
        with self.assertRaises(ValueError):LowRankOperator(np.eye(3)[:,:1],np.array([[1.1]]),"dissipative")
        with self.assertRaises(ValueError):LowRankOperator(np.eye(3)[:,:1],np.array([[.5]]),"isometry")
        for a in (self.bank.model("A").operator.axes,self.bank.model("A").operator.core,
                  self.f2.axes,self.f2.eigenvalues,self.train[0].source):
            with self.assertRaises(ValueError):a.setflags(write=True)

    def test_rfc02_factorized_tensor_transport(self):
        t=generate(17,180,"u4:roles:t");c=generate(1017,80,"u4:roles:c")
        x,y,e,_=flatten(t);xc,yc,ec,_=flatten(c)
        geo=PredictiveGeometry.learn(x,y,energy=.90)
        rb=RoleBank.fit(geo,x,e,xc,ec,calibration_future=yc,seed=17)
        index=role_index(rb,{"entity":self.x})
        ad,rd=index.anchor_digest(),rb.digest()
        z=index.anchor("entity");r=rb.prototypes[0].center
        op=self.bank.model("A").operator
        role_op=LowRankOperator(np.eye(geo.rank)[:,:2],np.array([[0.,1.],[-1.,0.]]),"isometry")
        a,b=factorized_fiber_step(z,r,op,role_op)
        np.testing.assert_allclose(np.kron(a,b),np.kron(z,r)@np.kron(op.dense(),role_op.dense()),atol=1e-10)
        self.assertEqual(ad,index.anchor_digest());self.assertEqual(rd,rb.digest())

    def test_transition_validation(self):
        t=self.train[0]
        with self.assertRaises(ValueError):replace(t,events=("duplicate",)*len(t.events))
        with self.assertRaises(ValueError):replace(t,target_frame=MetricFrame.identity(DIM,"foreign"))
        with self.assertRaises(ValueError):replace(t,target=np.full_like(t.target,float("nan")))


if __name__=="__main__":
    unittest.main()
