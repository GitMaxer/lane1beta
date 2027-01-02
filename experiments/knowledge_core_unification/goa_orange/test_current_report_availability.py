import unittest
from dataclasses import replace
import numpy as np
from ..hkb.body import KnowledgeBody,_receipt
from .test_current_report_relation_atlas import fixture
from .test_cross_space import witness
from .current_report_relation_atlas import read_report_endpoint
from .current_report_availability import (build_available_report_atlas,project_available_report_relations,direct_available_report_relations,
 retain_report_operands,migrate_current_report_availability)

class CurrentAvailabilityTests(unittest.TestCase):
    def _same(self,a,b):
        self.assertEqual(a.status,b.status);self.assertEqual(a.decision_sha,b.decision_sha);self.assertEqual(a.actual_groups,b.actual_groups);self.assertEqual(a.source_pins,b.source_pins);self.assertEqual(np.asarray(a.displacement,dtype='<f8').tobytes(),np.asarray(b.displacement,dtype='<f8').tobytes())
    def _revoke(self,b,sid):
        b.revoke(_receipt(b._active[sid][0]))
    def test_withdrawal_one_context_exact_retained_actor(self):
        b,r,v=fixture();ns=b._owner.namespace;a=build_available_report_atlas(b,ns,r,adaptive=False);self.assertEqual(a.status,'reported_availability_atlas_only')
        old=retain_report_operands(a.proof,tuple(read_report_endpoint(b,ns,q,allow_unavailable=True)for q in r),groups=('actual-group-1',))
        pairs=(('ctx0','ctx1'),('ctx1','ctx2'),('ctx2','ctx3'));before=project_available_report_relations(b,a.proof,pairs);self._revoke(b,'ctx0:1:0')
        z=migrate_current_report_availability(b,a.proof,'ctx0',old_operands=old,adaptive=True);self.assertEqual(z.status,'reported_availability_patch_only');self.assertEqual(z.hkb_calls,1);self.assertEqual(z.migrating_groups,1);self.assertEqual(z.removed_groups,1)
        out=project_available_report_relations(b,z.proof,pairs);direct=direct_available_report_relations(b,ns,r,pairs);self.assertNotIn('actual-group-1',out.results[0][2].actual_groups)
        for (_,_,p),(_,_,q)in zip(out.results,direct.results,strict=True):self._same(p,q)
        for i in (1,2):self._same(out.results[i][2],before.results[i][2])
        cold=project_available_report_relations(KnowledgeBody.loads(b.dumps()),z.proof,pairs)
        for (_,_,p),(_,_,q)in zip(out.results,cold.results,strict=True):self._same(p,q)
    def test_bounded_reread_and_rollback_when_old_missing(self):
        b,r,v=fixture();ns=b._owner.namespace;a=build_available_report_atlas(b,ns,r,adaptive=False);old=retain_report_operands(a.proof,(read_report_endpoint(b,ns,r[0]),),groups=('actual-group-1',));capsule=a.proof.capsule
        self._revoke(b,'ctx0:1:0')
        no=migrate_current_report_availability(b,a.proof,'ctx0',old_operands=());self.assertEqual(no.status,'old_changed_context_operand_required');self.assertEqual(a.proof.capsule,capsule)
        no=migrate_current_report_availability(b,a.proof,'ctx0',old_operands=old,max_context_reads=2);self.assertEqual(no.status,'affected_context_read_budget_refused');self.assertEqual(a.proof.capsule,capsule)
        z=migrate_current_report_availability(b,a.proof,'ctx0',old_operands=old,max_context_reads=4);self.assertEqual(z.status,'reported_availability_patch_only');self.assertEqual(z.hkb_calls,4);self.assertEqual(z.acquired_old_contexts,3)
        b.write(witness('ctx2','observer','entity',v[2,1],'actual-group-1',labels=r[2].labels,source='ctx2:1:0',event=r[2].event,revision=1),expected_prior=0)
        no=migrate_current_report_availability(b,a.proof,'ctx0',old_operands=old,max_context_reads=4);self.assertEqual(no.status,'historical_operand_unavailable');self.assertEqual(a.proof.capsule,capsule)
    def test_new_group_append_and_entire_context_unavailability_return(self):
        b,r,v=fixture(contexts=3,groups=3);ns=b._owner.namespace;a=build_available_report_atlas(b,ns,r,adaptive=False);before=project_available_report_relations(b,a.proof,(('ctx1','ctx2'),))
        b.write(witness('ctx0','observer','entity',v[0,1],'AAA-new',labels=r[0].labels,source='new-group',event=r[0].event));p=migrate_current_report_availability(b,a.proof,'ctx0');self.assertEqual(p.status,'reported_availability_patch_only');self.assertEqual(p.proof.groups,(*a.proof.groups,'AAA-new'));self.assertEqual(p.hkb_calls,1)
        self._same(project_available_report_relations(b,p.proof,(('ctx1','ctx2'),)).results[0][2],before.results[0][2])
        reads=tuple(read_report_endpoint(b,ns,q,allow_unavailable=True)for q in r);old=retain_report_operands(p.proof,reads)
        for sid in ('ctx0:0:0','ctx0:0:1','ctx0:1:0','ctx0:2:0','new-group'):self._revoke(b,sid)
        q=migrate_current_report_availability(b,p.proof,'ctx0',old_operands=old);self.assertEqual(q.status,'reported_availability_patch_only');self.assertEqual(q.proof.groups,p.proof.groups)
        out=project_available_report_relations(b,q.proof,(('ctx0','ctx1'),('ctx1','ctx2')));self.assertEqual(out.results[0][2].status,'insufficient_complete_endpoints');self._same(out.results[1][2],before.results[0][2])
        # Return previously retired group using a new source ID, same stable ID.
        b.write(witness('ctx0','observer','entity',v[0,1],'AAA-new',labels=r[0].labels,source='return-group',event=r[0].event));z=migrate_current_report_availability(b,q.proof,'ctx0');self.assertEqual(z.status,'reported_availability_patch_only');self.assertEqual(z.proof.groups,q.proof.groups)
        direct=direct_available_report_relations(b,ns,r,(('ctx0','ctx1'),('ctx1','ctx2')));out=project_available_report_relations(b,z.proof,(('ctx0','ctx1'),('ctx1','ctx2')))
        for (_,_,p),(_,_,q)in zip(out.results,direct.results,strict=True):self._same(p,q)
    def test_forged_old_operand_rejected(self):
        b,r,v=fixture();ns=b._owner.namespace;a=build_available_report_atlas(b,ns,r,adaptive=False);old=retain_report_operands(a.proof,(read_report_endpoint(b,ns,r[0]),),groups=('actual-group-1',));self._revoke(b,'ctx0:1:0')
        forged=replace(old[0],coordinate=tuple(np.asarray(old[0].coordinate)+.01));self.assertEqual(migrate_current_report_availability(b,a.proof,'ctx0',old_operands=(forged,)).status,'invalid_historical_operand')
    def test_compact_v2_stable_group_requalification_and_no_migration_authority(self):
        from .current_report_availability import compact_availability_proof,compact_availability_manifest,availability_manifest,project_compact_available_report_relations
        b,r,v=fixture();ns=b._owner.namespace;a=build_available_report_atlas(b,ns,r,adaptive=True)
        b.write(witness('ctx0','observer','entity',v[0,1],'AAA-new',labels=r[0].labels,source='new-group',event=r[0].event));z=migrate_current_report_availability(b,a.proof,'ctx0');self.assertEqual(z.status,'reported_availability_patch_only')
        p=compact_availability_proof(z.proof);self.assertLess(len(compact_availability_manifest(p)),len(availability_manifest(z.proof)))
        pairs=(('ctx0','ctx1'),('ctx1','ctx2'));f=project_available_report_relations(b,z.proof,pairs);c=project_compact_available_report_relations(KnowledgeBody.loads(b.dumps()),p,pairs)
        for (_,_,x),(_,_,y)in zip(f.results,c.results,strict=True):self._same(x,y)
        self.assertEqual(migrate_current_report_availability(b,p,'ctx0').status,'foreign_or_invalid_proof')
    def test_actual_dense_below_threshold_becomes_supported(self):
        from .current_report_availability import _new_proof
        from .current_report_relation_atlas import _records
        from .relation_availability import MutableDenseRelationAtlas
        b,r,v=fixture(contexts=2,groups=3);ns=b._owner.namespace
        self._revoke(b,'ctx0:2:0');self._revoke(b,'ctx1:1:0')
        a=build_available_report_atlas(b,ns,r,adaptive=False);reads=tuple(read_report_endpoint(b,ns,q)for q in r);model=MutableDenseRelationAtlas(_records(reads,a.proof.groups),2)
        proof=_new_proof(ns,r,tuple(x.receipt for x in reads),a.proof.groups,2,model)
        old=project_available_report_relations(b,proof,(('ctx0','ctx1'),)).results[0][2];self.assertEqual(old.status,'insufficient_shared_actual_groups');self.assertEqual(old.actual_groups,('actual-group-0',))
        b.write(witness('ctx1','observer','entity',v[1,1],'actual-group-1',labels=r[1].labels,source='return-1',event=r[1].event))
        patch=migrate_current_report_availability(b,proof,'ctx1',adaptive=False);self.assertEqual(patch.status,'reported_availability_patch_only');self.assertEqual(patch.hkb_calls,2);self.assertEqual(patch.new_storage,'dense')
        p=project_available_report_relations(b,patch.proof,(('ctx0','ctx1'),)).results[0][2];self.assertEqual(p.status,'reported_numeric_candidate_only');self.assertEqual(p.actual_groups,('actual-group-0','actual-group-1'))
    def test_event_conflict_atomic_refusal(self):
        b,r,v=fixture();ns=b._owner.namespace;a=build_available_report_atlas(b,ns,r);before=project_available_report_relations(b,a.proof,(('ctx1','ctx2'),)).results[0][2]
        b.write(witness('ctx0','observer','other',v[0,1],'external-conflict',labels=r[0].labels,source='conflict',event=r[0].event))
        z=migrate_current_report_availability(b,a.proof,'ctx0');self.assertNotEqual(z.status,'reported_availability_patch_only');self.assertIsNone(z.proof)
        self._same(project_available_report_relations(b,a.proof,(('ctx1','ctx2'),)).results[0][2],before)
