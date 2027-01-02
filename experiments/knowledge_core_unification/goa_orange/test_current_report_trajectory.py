import unittest
from dataclasses import replace
from itertools import combinations
from fractions import Fraction
import numpy as np
from ..hkb.body import KnowledgeBody,_receipt
from .test_current_report_relation_atlas import fixture
from .test_cross_space import witness,packet
from .current_report_trajectory import current_report_trajectories
from .current_report_relation_atlas import read_report_endpoint
from .benchmark_current_report_relation_atlas import same

def equivalent(a,b):
    return (a.status==b.status and a.path==b.path and a.common_groups==b.common_groups and a.common_source_pins==b.common_source_pins
        and a.endpoint_bindings==b.endpoint_bindings and a.endpoint_statuses==b.endpoint_statuses and a.source_status==b.source_status and a.reported_disagreement==b.reported_disagreement
        and np.asarray(a.same_group_steps,dtype='<f8').tobytes()==np.asarray(b.same_group_steps,dtype='<f8').tobytes()
        and np.asarray(a.displacement,dtype='<f8').tobytes()==np.asarray(b.displacement,dtype='<f8').tobytes()
        and np.asarray(a.naive_step_sum,dtype='<f8').tobytes()==np.asarray(b.naive_step_sum,dtype='<f8').tobytes()
        and a.independent_exact_sum==b.independent_exact_sum and a.rounded_common_step_sum==b.rounded_common_step_sum and a.independent_exact_equal_to_common==b.independent_exact_equal_to_common and a.direct_exact_equal_to_common==b.direct_exact_equal_to_common
        and a.explicit_request_sha==b.explicit_request_sha and a.decision_sha==b.decision_sha and same(a.direct_endpoints,b.direct_endpoints)
        and all(same(x,y)for x,y in zip(a.independent_edges,b.independent_edges,strict=True)))

class ReportTrajectoryTests(unittest.TestCase):
    def test_exact_common_groups_order_and_direct_endpoint(self):
        for miss in (False,True):
            b,r,v=fixture(missing=miss,contexts=5);ns=b._owner.namespace;p=(('ctx0','ctx1','ctx2'),('ctx2','ctx1','ctx0'),('ctx3','ctx1','ctx4','ctx2'))
            a=current_report_trajectories(b,ns,r,p);d=current_report_trajectories(b,ns,r,p,mode='direct')
            self.assertEqual(a.hkb_calls,5);self.assertEqual(a.raw_source_reads,d.raw_source_reads)
            self.assertTrue(all(equivalent(x,y)for x,y in zip(a.results,d.results,strict=True)))
            un=current_report_trajectories(b,ns,r,p,mode='integer');self.assertTrue(all(equivalent(x,y)for x,y in zip(a.results,un.results,strict=True)));self.assertGreater(a.subset_cache_hits,0)
            for q in a.results:
                self.assertEqual(q.status,'reported_common_group_trajectory_only')
                by={c:{g:x for g,x,_ in read_report_endpoint(b,ns,next(t for t in r if t.context==c)).values}for c in q.path}
                expected=tuple(float(sum((Fraction(by[q.path[-1]][g][j])-Fraction(by[q.path[0]][g][j])for g in q.common_groups),Fraction(0))/len(q.common_groups))for j in range(4))
                self.assertEqual(np.asarray(q.displacement,dtype='<f8').tobytes(),np.asarray(expected,dtype='<f8').tobytes())
                if not miss:self.assertEqual(q.displacement,q.direct_endpoints.displacement)
            np.testing.assert_array_equal(a.results[0].displacement,-np.asarray(a.results[1].displacement))
            self.assertNotEqual(a.results[0].decision_sha,a.results[1].decision_sha)
    def test_edges_qualified_but_path_insufficient(self):
        b,r,v=fixture(contexts=3,groups=3);ns=b._owner.namespace
        for i,g in enumerate((0,1,2)):
            for sid in tuple(b._active):
                if sid.startswith(f'ctx{i}:{g}:'):b.revoke(_receipt(b._active[sid][0]))
        z=current_report_trajectories(b,ns,r,(('ctx0','ctx1','ctx2'),),min_groups=1)
        # HKB minimum 2 disallows min1; use 4 actual groups and pair support>=2.
        self.assertEqual(z.status,'invalid_trajectory_policy')
        b,r,v=fixture(contexts=3,groups=4);ns=b._owner.namespace
        for i,g in enumerate((0,1,2)):
            for sid in tuple(b._active):
                if sid.startswith(f'ctx{i}:{g}:'):b.revoke(_receipt(b._active[sid][0]))
        z=current_report_trajectories(b,ns,r,(('ctx0','ctx1','ctx2'),));q=z.results[0]
        self.assertEqual(q.status,'insufficient_common_actual_groups');self.assertEqual(q.common_groups,('actual-group-3',))
        self.assertEqual(len(q.independent_edges),2);self.assertTrue(all(v.status=='reported_numeric_candidate_only'for v in q.independent_edges));self.assertEqual(q.displacement,());self.assertIsNone(q.decision_sha);self.assertFalse(q.execution_permitted)
    def test_unknown_conflict_and_unrelated_paths(self):
        b,r,v=fixture(contexts=5);ns=b._owner.namespace;paths=(('ctx0','ctx1','ctx2'),('ctx2','ctx3','ctx4'))
        prior=current_report_trajectories(b,ns,r,paths)
        for sid in tuple(b._active):
            if sid.startswith('ctx1:'):b.revoke(_receipt(b._active[sid][0]))
        z=current_report_trajectories(b,ns,r,paths)
        self.assertEqual(z.results[0].status,'insufficient_common_actual_groups')
        self.assertEqual(z.results[0].direct_endpoints.status,'reported_numeric_candidate_only')
        self.assertTrue(equivalent(z.results[1],prior.results[1]))
        b.write(witness('ctx0','observer','other',v[0,1],'new-event',labels=r[0].labels,source='event-conflict',event=r[0].event))
        z=current_report_trajectories(b,ns,r,paths);self.assertEqual(z.results[0].status,'path_endpoint_refused')
        self.assertTrue(equivalent(z.results[1],prior.results[1]))
    def test_cold_and_source_local_revision(self):
        b,r,v=fixture(contexts=5);ns=b._owner.namespace;p=(('ctx0','ctx1','ctx2'),('ctx2','ctx3','ctx4'))
        a=current_report_trajectories(b,ns,r,p);cold=current_report_trajectories(KnowledgeBody.loads(b.dumps()),ns,r,p)
        self.assertTrue(all(equivalent(x,y)for x,y in zip(a.results,cold.results,strict=True)))
        b.write(witness('ctx1','observer','entity',v[1,2]+.01,'actual-group-2',labels=r[1].labels,source='ctx1:2:0',event=r[1].event,revision=1),expected_prior=0)
        q=current_report_trajectories(b,ns,r,p)
        self.assertNotEqual(a.results[0].decision_sha,q.results[0].decision_sha);self.assertEqual(a.results[0].displacement,q.results[0].displacement)
        self.assertTrue(equivalent(a.results[1],q.results[1]))
    def test_scope_and_explicit_inventory_refusal_no_reads(self):
        b,r,v=fixture();ns=b._owner.namespace
        for paths in ((('ctx0','ctx1','ctx0'),),(('ctx0','unknown'),),(('ctx0',),),(('ctx0','ctx1'),('ctx0','ctx1'))):
            q=current_report_trajectories(b,ns,r,paths);self.assertEqual(q.status,'incompatible_trajectory_inventory');self.assertEqual(q.hkb_calls,0)
        for x in (replace(r[1],packet=packet('ctx1','observer',time=2)),replace(r[1],target_identity='other')):
            q=current_report_trajectories(b,ns,(r[0],x),(('ctx0','ctx1'),));self.assertEqual(q.status,'incompatible_trajectory_inventory');self.assertEqual(q.hkb_calls,0)
    def test_reverse_signed_zero_and_two_endpoint_direct_parity(self):
        b,r,v=fixture(contexts=3,groups=3);ns=b._owner.namespace
        for i in (1,2):
            for g in range(3):
                b.write(witness(f'ctx{i}','observer','entity',v[0,g],f'actual-group-{g}',labels=r[i].labels,source=f'ctx{i}:{g}:0',event=r[i].event,revision=1),expected_prior=0)
                if g==0:b.write(witness(f'ctx{i}','observer','entity',v[0,g],f'actual-group-{g}',labels=r[i].labels,source=f'ctx{i}:{g}:1',event=r[i].event,revision=1),expected_prior=0)
        q=current_report_trajectories(b,ns,r,(('ctx2','ctx1','ctx0'),('ctx0','ctx2')))
        for x in q.results:
            self.assertEqual(x.status,'reported_common_group_trajectory_only')
            self.assertEqual(np.asarray(x.displacement,dtype='<f8').tobytes(),np.asarray(x.direct_endpoints.displacement,dtype='<f8').tobytes())
            self.assertTrue(x.independent_exact_equal_to_common)
        self.assertTrue(np.signbit(q.results[0].displacement).all())
