import unittest
from dataclasses import replace
from itertools import combinations
from ..hkb.body import KnowledgeBody,_receipt
from .test_current_report_relation_atlas import fixture
from .test_cross_space import witness
from .benchmark_current_report_relation_atlas import same
from .current_report_availability import build_available_report_atlas,project_available_report_relations,direct_available_report_relations
from .current_report_batch_migration import migrate_current_report_batch

class BatchMigrationTests(unittest.TestCase):
    def _base(self,**kwargs):
        b,r,v=fixture(**kwargs);a=build_available_report_atlas(b,b._owner.namespace,r,adaptive=False,retain_groups=('actual-group-1','actual-group-2'))
        return b,r,v,a
    def _revoke(self,b,s):b.revoke(_receipt(b._active[s][0]))
    def _write(self,b,r,v,i,g,name=None,source=None,revision=0):
        b.write(witness(r[i].context,'observer','entity',v[i,g],name or f'actual-group-{g}',labels=r[i].labels,source=source or f'ctx{i}:{g}:0',event=r[i].event,revision=revision),**({'expected_prior':revision-1}if revision else{}))
    def test_overlap_migration_value_current_and_unrelated_pair(self):
        b,r,v,a=self._base(contexts=5);ns=b._owner.namespace;pairs=tuple(combinations((q.context for q in r),2));prior=project_available_report_relations(b,a.proof,pairs)
        self._revoke(b,'ctx0:1:0');self._write(b,r,v,0,1,name='new-group',source='new0')
        vv=dict(v);vv[1,1]=v[1,1]+.01;vv[1,2]=v[1,2]-.01
        self._write(b,r,vv,1,1,revision=1);self._write(b,r,vv,1,2,revision=1)
        self._write(b,r,v,2,1,name='new-group',source='new2')
        state=b.dumps();z=migrate_current_report_batch(b,a.proof,('ctx2','ctx1','ctx0'),old_operands=a.retained_operands)
        self.assertEqual(z.status,'reported_batch_patch_only');self.assertEqual(z.hkb_calls,3);self.assertEqual(z.availability_actors,2);self.assertEqual(z.value_only_endpoints,1)
        self.assertEqual(z.proof.groups,(*a.proof.groups,'new-group'));self.assertEqual(b.dumps(),state)
        out=project_available_report_relations(b,z.proof,pairs);direct=direct_available_report_relations(b,ns,r,pairs)
        self.assertTrue(all(same(p[2],q[2])for p,q in zip(out.results,direct.results,strict=True)))
        self.assertTrue(same(out.results[-1][2],prior.results[-1][2]))
        cold=project_available_report_relations(KnowledgeBody.loads(b.dumps()),z.proof,pairs)
        self.assertTrue(all(same(p[2],q[2])for p,q in zip(out.results,cold.results,strict=True)))
    def test_two_changed_contexts_unchanged_operand_recovery(self):
        b,r,v,a=self._base();self._revoke(b,'ctx0:1:0')
        old=tuple(x for x in a.retained_operands if x.context=='ctx0')
        z=migrate_current_report_batch(b,a.proof,('ctx0','ctx1'),old_operands=old,max_context_reads=4)
        self.assertEqual(z.status,'reported_batch_patch_only');self.assertEqual(z.hkb_calls,4);self.assertEqual(z.acquired_old_contexts,2)
        q=migrate_current_report_batch(b,a.proof,('ctx0','ctx1'),old_operands=old,max_context_reads=3)
        self.assertEqual(q.status,'affected_context_read_budget_refused');self.assertIsNone(q.proof)
    def test_conflict_after_first_read_and_missing_historical_atomic(self):
        b,r,v,a=self._base();self._revoke(b,'ctx0:1:0');vv=dict(v);vv[1,2]=v[1,2]+.01
        self._write(b,r,vv,1,2,source='conflict')
        state=b.dumps();prior=a.proof.capsule
        z=migrate_current_report_batch(b,a.proof,('ctx0','ctx1'),old_operands=a.retained_operands)
        self.assertEqual(z.status,'within_group_conflict_batch_refused');self.assertEqual(z.hkb_calls,2);self.assertIsNone(z.proof);self.assertEqual(b.dumps(),state);self.assertEqual(a.proof.capsule,prior)
        z=migrate_current_report_batch(b,a.proof,('ctx0','ctx2'))
        self.assertEqual(z.status,'old_changed_context_operand_required');self.assertIsNone(z.proof)
        forged=replace(a.retained_operands[0],coordinate=(0.,)*4)
        z=migrate_current_report_batch(b,a.proof,('ctx0','ctx1'),old_operands=(forged,))
        self.assertEqual(z.status,'invalid_historical_operand');self.assertEqual(z.hkb_calls,0)
    def test_tombstones_two_context_return_and_order_invariant(self):
        b,r,v,a=self._base(contexts=2,groups=5)
        for i in range(2):self._revoke(b,f'ctx{i}:1:0')
        z=migrate_current_report_batch(b,a.proof,('ctx1','ctx0'),old_operands=a.retained_operands)
        self.assertEqual(z.status,'reported_batch_patch_only');self.assertEqual(z.proof.groups,a.proof.groups)
        for i in range(2):self._write(b,r,v,i,1,source=f'return{i}')
        p=migrate_current_report_batch(b,z.proof,('ctx1','ctx0'));q=migrate_current_report_batch(b,z.proof,('ctx0','ctx1'))
        self.assertEqual(p.status,'reported_batch_patch_only');self.assertEqual(p.proof.groups,a.proof.groups);self.assertEqual(p.proof,q.proof)
    def test_unlisted_stale_context_is_not_authorized(self):
        b,r,v,a=self._base();self._write(b,r,v,2,2,revision=1);self._write(b,r,v,0,1,revision=1)
        z=migrate_current_report_batch(b,a.proof,('ctx0',),old_operands=a.retained_operands)
        self.assertEqual(z.status,'reported_batch_patch_only')
        out=project_available_report_relations(b,z.proof,(('ctx0','ctx1'),('ctx0','ctx2')))
        self.assertEqual(out.results[1][2].status,'stale_endpoint_receipt')
    def test_atomically_refuses_if_fewer_than_two_contexts_remain(self):
        b,r,v=fixture(contexts=3,groups=3);ns=b._owner.namespace;a=build_available_report_atlas(b,ns,r,retain_groups=tuple(f'actual-group-{i}'for i in range(3)),adaptive=False)
        for i in range(2):
            for g in range(3):self._revoke(b,f'ctx{i}:{g}:0')
            self._revoke(b,f'ctx{i}:0:1')
        state=b.dumps();z=migrate_current_report_batch(b,a.proof,('ctx0','ctx1'),old_operands=a.retained_operands)
        self.assertEqual(z.status,'insufficient_complete_endpoints');self.assertIsNone(z.proof);self.assertEqual(b.dumps(),state)
    def test_batch_refuses_duplicate_and_foreign_namespace(self):
        b,r,v,a=self._base();other,_,_=fixture(seed=431)
        self.assertEqual(migrate_current_report_batch(other,a.proof,('ctx0','ctx1')).status,'foreign_or_invalid_proof')
        self.assertEqual(migrate_current_report_batch(b,a.proof,('ctx0','ctx0')).status,'invalid_batch_policy')
        self.assertEqual(migrate_current_report_batch(b,a.proof,('ctx0','ctx1'),old_operands=(*a.retained_operands,a.retained_operands[0])).status,'invalid_historical_operand')
    def test_new_context_receipt_and_source_local_requalification(self):
        b,r,v,a=self._base();self._write(b,r,v,0,1,name='new-one',source='new1')
        self._write(b,r,v,1,1,name='new-one',source='new2')
        p=migrate_current_report_batch(b,a.proof,('ctx0','ctx1'))
        self.assertEqual(p.status,'reported_batch_patch_only');self.assertEqual(p.hkb_calls,2)
        out=project_available_report_relations(b,p.proof,(('ctx0','ctx1'),('ctx2','ctx3')))
        self.assertIn('new-one',out.results[0][2].actual_groups)
        self.assertNotIn('new-one',out.results[1][2].actual_groups)
        self._revoke(b,'new2')
        out=project_available_report_relations(b,p.proof,(('ctx0','ctx1'),('ctx2','ctx3')))
        self.assertEqual(out.results[0][2].status,'stale_endpoint_receipt')
        self.assertEqual(out.results[1][2].status,'reported_numeric_candidate_only')
    def test_event_identity_conflict_rolls_back_whole_batch(self):
        b,r,v,a=self._base();self._revoke(b,'ctx0:1:0')
        b.write(witness('ctx1','observer','other',v[1,2],'foreign-event-group',labels=r[1].labels,source='event-conflict',event=r[1].event))
        state=b.dumps();z=migrate_current_report_batch(b,a.proof,('ctx0','ctx1'),old_operands=a.retained_operands)
        self.assertEqual(z.status,'event_conflict_or_ambiguity');self.assertEqual(z.hkb_calls,2);self.assertIsNone(z.proof);self.assertEqual(b.dumps(),state)
