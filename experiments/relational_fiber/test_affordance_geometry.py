"""RFC-06 invariants: receipt supervision, calibration, risk, certified index and overlays."""
from dataclasses import replace
import unittest
import numpy as np

from affordance_audit import make_world,dataset,observations
from planning_audit import learn
from recurrent_planning import GeometricCatalog,EvidenceLedger,EdgeReceipt,GeometricPlanner,SearchBudget
from predictive_affordance import (AffordanceSample,AffordanceBank,AffordancePlanner,
                                    PrequentialGate,Estimate,HEADS)
from hierarchical_geometry import (CertifiedBallTree,adaptive_neighbors,sparse_catalog,
                                   Regions,PortalOverlay,confirmed_dijkstra,HierarchicalConfirmedPlanner)
from transport_audit import orbit,group
from connectome import RelationalFiberConnectome


class AffordanceGeometryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m,cls.u,cls.f,cls.b=learn(17)
        cls.c,cls.hidden,cls.cue,_=make_world(17,9000,"unit",cls.m,cls.u,cls.f,cls.b)
        cls.idx,cls.points=orbit(1717,cls.u,group(),"u6:clean")
        cls.clean=GeometricCatalog.build(cls.idx,cls.b,cls.f,world="u6clean",epoch="0")
        train,_=dataset(17,4000,12,"u6fit",cls.m,cls.u,cls.f,cls.b)
        val,_=dataset(17,4100,6,"u6val",cls.m,cls.u,cls.f,cls.b)
        cal,_=dataset(17,4200,6,"u6cal",cls.m,cls.u,cls.f,cls.b)
        cls.parts=(train,val,cal)
        cls.model=AffordanceBank.fit(cls.b,train,val,cal,min_bin=8,min_worlds=2)
        cls.start=cls.c.ids[0];cls.goal=cls.c.ids[-1]

    def setUp(self):
        self.l=EvidenceLedger(self.c);self.seq=0

    def receipt(self,c,l,source,r,target=None,*,blocked=False,record=True):
        self.seq+=1
        e=EdgeReceipt(c.scope,f"u6:event:{self.seq}","unit_sensor",source,r,
                      source if blocked else target,"blocked" if blocked else "traversed")
        if record:l.record(e)
        return e

    def clean_receipt(self,l,node,r):
        return self.receipt(self.clean,l,node,r,self.clean.proposals[node,r].target)

    def test_return_label_requires_actual_contiguous_witness(self):
        c=self.clean;l=EvidenceLedger(c);start=c.ids[0]
        initial=self.clean_receipt(l,start,"A");trace=[];node=initial.destination
        for _ in range(3):
            e=self.clean_receipt(l,node,"A");trace.append(e);node=e.destination
        self.assertEqual(node,start)
        s=AffordanceSample.from_evidence(c,l,self.cue,initial,trace)
        self.assertEqual((s.available,s.nominal,s.return3),(1,1,1))
        self.assertEqual(len(s.events),4)
        with self.assertRaises(ValueError):s.source.flags.writeable=True
        with self.assertRaises(ValueError):AffordanceSample.from_evidence(c,l,self.cue,initial,trace[:1])
        with self.assertRaises(ValueError):AffordanceSample.from_evidence(c,l,self.cue,initial,trace[::-1])

    def test_blocked_has_no_recovery_label(self):
        e=self.receipt(self.c,self.l,self.start,"A",blocked=True)
        s=AffordanceSample.from_evidence(self.c,self.l,self.cue,e)
        self.assertEqual(s.available,0);self.assertIsNone(s.return3)
        with self.assertRaises(ValueError):AffordanceSample.from_evidence(self.c,self.l,self.cue,e,(e,))

    def test_unrecorded_and_conflicted_receipts_rejected(self):
        e=self.receipt(self.c,self.l,self.start,"A",blocked=True,record=False)
        with self.assertRaises(ValueError):AffordanceSample.from_evidence(self.c,self.l,self.cue,e)
        self.l.record(e)
        target=next(z for z in self.c.ids if z!=self.start)
        self.receipt(self.c,self.l,self.start,"A",target)
        with self.assertRaises(ValueError):AffordanceSample.from_evidence(self.c,self.l,self.cue,e)

    def test_training_partition_world_and_event_leakage(self):
        train,val,cal=self.parts
        for a,b,c in ((train,train,cal),(train,val+[replace(train[0],world="other")],cal),
                      ([replace(train[0],events=(next(iter(self.b.seen_events)),))]+train[1:],val,cal)):
            with self.assertRaises(ValueError):AffordanceBank.fit(self.b,a,b,c,min_bin=8,min_worlds=2)
        with self.assertRaises(ValueError):AffordanceBank.fit(self.b,train,val,cal,max_samples=1)

    def test_active_heads_immutable_and_supported_estimates(self):
        self.assertTrue(any(h.active for h in self.model.heads.values()))
        h=next(iter(self.model.heads.values()))
        with self.assertRaises(ValueError):h.coefficients.flags.writeable=True
        with self.assertRaises(TypeError):self.model.heads["A","available"]=None
        supported=0
        for i in self.c.ids:
            for r in self.c.costs:
                q=self.model.predict(self.b,r,self.c.anchor(i),self.cue)
                self.assertEqual(set(q),set(HEADS))
                for v in q.values():
                    if v.probability is not None:
                        supported+=1;self.assertTrue(0<=v.probability<=1)
                        self.assertGreaterEqual(v.support,8)
        self.assertGreater(supported,0)

    def test_outside_cue_and_unknown_relation_abstain(self):
        q=self.model.predict(self.b,"A",self.c.anchor(self.start),self.cue*3)
        self.assertTrue(all(x.probability is None for x in q.values()))
        q=self.model.predict(self.b,"missing",self.c.anchor(self.start),self.cue)
        self.assertTrue(all(x.status=="unknown_relation" for x in q.values()))
        with self.assertRaises(ValueError):self.model.predict(self.b,"A",self.c.anchor(self.start),self.cue*10)

    def test_pure_search_does_not_add_evidence(self):
        p=AffordancePlanner(self.c,self.model,self.cue)
        a=p.search(self.l,self.start,self.goal,alternatives=1)
        self.assertEqual(self.l.version,0)
        if a.hypotheses:self.assertEqual(a.hypotheses[0].status,"geometric_candidate")
        self.assertEqual(p.score_evaluations,len(self.c.proposals))
        self.assertGreater(p.score_operator_macs,0)
        with self.assertRaises(ValueError):AffordancePlanner(self.c,self.model,self.cue,max_scores=1)

    def test_risk_astar_matches_dijkstra_same_graph(self):
        p=AffordancePlanner(self.c,self.model,self.cue)
        a=p.search(self.l,self.start,self.goal,alternatives=1)
        b=p.search(self.l,self.start,self.goal,alternatives=1,use_potential=False)
        self.assertEqual(bool(a.hypotheses),bool(b.hypotheses))
        if a.hypotheses:self.assertAlmostEqual(a.hypotheses[0].cost,b.hypotheses[0].cost)

    def test_zero_weight_exact_rfc05_fallback(self):
        p=AffordancePlanner(self.c,self.model,self.cue,risk_weight=0.)
        a=p.search(self.l,self.start,self.goal,alternatives=1)
        b=GeometricPlanner(self.c).search(self.l,self.start,self.goal,alternatives=1)
        self.assertEqual(a,b)

    def test_observed_redirect_overrides_prior_and_blocked_skipped(self):
        p=AffordancePlanner(self.c,self.model,self.cue)
        self.receipt(self.c,self.l,self.start,"A",self.goal)
        self.receipt(self.c,self.l,self.start,"B",blocked=True)
        a=p.search(self.l,self.start,self.goal,alternatives=1,allow_unknown=False)
        h=a.hypotheses[0]
        self.assertEqual(h.status,"evidence_path")
        self.assertEqual(h.relations,("A",));self.assertEqual(h.energy,h.cost)

    def test_monitor_requires_independent_unique_receipts(self):
        scores={k:{t:Estimate(.99,.5,"candidate") for t in HEADS} for k in self.c.proposals}
        gate=PrequentialGate(self.c,scores,min_edges=2,margin=.05)
        gate.update(self.l)
        self.receipt(self.c,self.l,self.start,"A",blocked=True)
        self.assertFalse(gate.update(self.l));self.assertEqual(gate.support,1)
        self.receipt(self.c,self.l,self.start,"A",blocked=True)
        self.assertFalse(gate.update(self.l));self.assertEqual(gate.support,1)
        self.receipt(self.c,self.l,self.goal,"B",blocked=True)
        self.assertTrue(gate.update(self.l));self.assertEqual(gate.reason,"prequential_loss_excess")
        self.assertTrue(gate.update(self.l))

    def test_monitor_conflict_sticky_and_scope_bound(self):
        p=AffordancePlanner(self.c,self.model,self.cue);g=p.monitor;g.update(self.l)
        self.receipt(self.c,self.l,self.start,"A",self.goal);g.update(self.l)
        self.receipt(self.c,self.l,self.start,"A",blocked=True)
        self.assertTrue(g.update(self.l));self.assertEqual(g.reason,"contradictory_evidence")
        with self.assertRaises(ValueError):g.update(EvidenceLedger(self.c))
        out=p.search(self.l,self.start,self.goal,alternatives=1)
        baseline=GeometricPlanner(self.c).search(self.l,self.start,self.goal,alternatives=1)
        self.assertEqual(out.hypotheses,baseline.hypotheses)

    def test_monitor_preexisting_receipts_not_posthoc_evidence(self):
        self.receipt(self.c,self.l,self.start,"A",blocked=True)
        p=AffordancePlanner(self.c,self.model,self.cue);p.monitor.update(self.l)
        self.assertEqual(p.monitor.support,0)

    def test_balltree_exact_top_two(self):
        rng=np.random.default_rng(42);x=rng.normal(size=(257,12))
        tree=CertifiedBallTree.build(x,leaf_size=8)
        for q in rng.normal(size=(20,12)):
            out=tree.query(q);d=np.linalg.norm(x-q,axis=1)
            self.assertTrue(out.certified)
            self.assertEqual(out.indices,tuple(np.argsort(d)[:2]))
            np.testing.assert_allclose(out.distances,np.sort(d)[:2],atol=1e-12)

    def test_balltree_tie_and_budget(self):
        x=np.array([[0.,0.],[0.,0.],[1.,0.],[-1.,0.]])
        t=CertifiedBallTree.build(x,leaf_size=2)
        q=t.query(np.zeros(2));self.assertEqual(q.indices,(0,1));self.assertTrue(q.certified)
        self.assertFalse(t.query(np.zeros(2),max_evaluations=1).certified)
        self.assertFalse(t.query(np.zeros(2),max_visits=0).certified)
        with self.assertRaises(ValueError):CertifiedBallTree.build(x,max_evaluations=1)

    def test_adaptive_batch_certifies_and_falls_back(self):
        rng=np.random.default_rng(14);x=rng.normal(size=(256,64));q=rng.normal(size=(20,64))
        t=CertifiedBallTree.build(x)
        batch=adaptive_neighbors(t,q,max_evaluations=100_000)
        self.assertEqual(batch.mode,"dense_fallback")
        for a,b in zip(q,batch.results):
            self.assertTrue(b.certified)
            self.assertEqual(b.indices,tuple(np.argsort(np.linalg.norm(x-a,axis=1))[:2]))
        tight=adaptive_neighbors(t,q,max_evaluations=10)
        self.assertLessEqual(tight.evaluations,10);self.assertFalse(any(z.certified for z in tight.results))

    def test_sparse_catalog_matches_dense_and_budget_abstains(self):
        s=sparse_catalog(self.idx,self.b,self.f,world="u6clean",epoch="0")
        self.assertEqual(s.certified_queries,len(self.clean.proposals))
        self.assertEqual({k:p.target for k,p in s.catalog.proposals.items()},
                         {k:p.target for k,p in self.clean.proposals.items()})
        exhausted=sparse_catalog(self.idx,self.b,self.f,world="u6clean",epoch="0",max_query_evaluations=0)
        self.assertTrue(all(p.target is None for p in exhausted.catalog.proposals.values()))
        self.assertEqual(exhausted.uncertified_queries,len(exhausted.catalog.proposals))
        self.assertNotEqual(s.catalog.scope,exhausted.catalog.scope)

    def test_sparse_duplicate_anchors_no_false_target(self):
        a=self.idx.anchor(self.idx.ids[0]);i=RelationalFiberConnectome({"x":a,"y":a},("entity",))
        c=sparse_catalog(i,self.b,self.f,world="dup",epoch="0")
        self.assertTrue(all(p.target is None for p in c.catalog.proposals.values()))

    def witnessed_graph(self):
        c=self.clean;l=EvidenceLedger(c)
        for k,p in c.proposals.items():
            if p.target is not None:self.receipt(c,l,k[0],k[1],p.target)
        return c,l

    def test_overlay_exact_energy_and_primitive_receipts(self):
        c,l=self.witnessed_graph();regions=Regions.discover(c,radius=.25,max_regions=8)
        o=PortalOverlay.build(l,regions)
        for a,z in zip(c.ids[:8],reversed(c.ids[-8:])):
            plain=confirmed_dijkstra(l,a,z);q=o.query(l,a,z)
            self.assertEqual(plain.status,q.status)
            if q.energy is not None:
                self.assertAlmostEqual(q.energy,plain.energy)
                node=a
                for e in q.edges:
                    self.assertEqual(e.source,node)
                    self.assertEqual(l.edge(node,e.relation).destination,e.destination)
                    self.assertTrue(set(e.event_ids).issubset(l.edge(node,e.relation).event_ids));node=e.destination
                self.assertEqual(node,z)

    def test_overlay_empty_ledger_never_invents_edges(self):
        r=Regions.discover(self.c,radius=.5)
        o=PortalOverlay.build(self.l,r)
        self.assertEqual(o.query(self.l,self.start,self.goal).status,"unknown")
        self.assertEqual(len(o.arcs),0)

    def test_overlay_stale_conflict_and_other_ledger(self):
        c,l=self.witnessed_graph();r=Regions.discover(c,radius=.4);o=PortalOverlay.build(l,r)
        a=c.ids[0];z=c.ids[-1];self.assertTrue(o.valid(l))
        other=EvidenceLedger(c);self.assertEqual(o.query(other,a,z).status,"stale")
        self.receipt(c,l,a,"A",blocked=True)
        self.assertEqual(o.query(l,a,z).status,"stale")

    def test_agreeing_receipt_preserves_overlay_and_controller_adapter(self):
        c,l=self.witnessed_graph();r=Regions.discover(c,radius=.4);o=PortalOverlay.build(l,r)
        a=c.ids[0];z=c.proposals[a,"A"].target
        old=l.edge(a,"A").event_ids
        self.receipt(c,l,a,"A",z)
        self.assertTrue(o.valid(l));self.assertEqual(o.lease.scans,1)
        p=HierarchicalConfirmedPlanner(c,o)
        out=p.search(l,a,z,alternatives=1,allow_unknown=False)
        self.assertEqual(out.hypotheses[0].status,"evidence_path")
        self.assertTrue(set(old).issubset(l.edge(a,"A").event_ids))
        self.assertEqual(p.overlay_queries,1)
        self.receipt(c,l,a,"A",blocked=True)
        self.assertFalse(o.valid(l))
        p.search(l,a,z,alternatives=1,allow_unknown=False)
        self.assertEqual(p.fallbacks,1)

    def test_overlay_build_and_query_work_caps(self):
        c,l=self.witnessed_graph();r=Regions.discover(c,radius=.2,max_regions=8)
        with self.assertRaises(ValueError):Regions.discover(c,radius=.2,max_evaluations=1)
        with self.assertRaises(ValueError):PortalOverlay.build(l,r,max_macros=1)
        o=PortalOverlay.build(l,r);a=c.ids[0];z=c.ids[-1]
        q=o.query(l,a,z,max_expansions=0,max_scans=0)
        self.assertEqual(q.status,"budget");self.assertFalse(q.edges)
        self.assertEqual(confirmed_dijkstra(l,a,z,max_expansions=0).status,"budget")

    def test_hierarchy_respects_directed_missing_edges_and_limit(self):
        c=self.clean;l=EvidenceLedger(c);a=c.ids[0];z=c.proposals[a,"A"].target
        self.receipt(c,l,a,"A",z)
        r=Regions.discover(c,radius=.4);o=PortalOverlay.build(l,r)
        self.assertEqual(o.query(l,a,z).status,"evidence_path")
        self.assertEqual(o.query(l,z,a).status,"unknown")
        self.assertEqual(o.query(l,a,z,max_steps=0).status,"budget")


if __name__=="__main__":
    unittest.main()
