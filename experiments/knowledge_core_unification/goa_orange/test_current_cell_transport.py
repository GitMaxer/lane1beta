"""G74 current simplex evidence plus CSA29 current map: separate bindings."""
from dataclasses import replace
import unittest
import numpy as np
from .current_cell_transport import current_cell_spec,transport_current_cell,transport_current_full,affine_from_shared
from .cycle_sync_hkb import fit_sync_hkb
from .test_cycle_sync_hkb import fixture
from .test_cross_space import packet,witness
from ..goa_orange_integration.observed_facet_bounds import FacetRequest
from ..goa_orange_integration.triangular_facet_wire import issue_current_triangle,triangle_receipt_wire
from ..goa_orange_integration.quantized_facet_wire import issue_current_precision,receipt_wire


def setup(width=4,shift=.04):
    b,s,p,c,q,setup,coords=fixture(width=width,held_shift=shift);a=fit_sync_hkb(b,s,p,c,tolerance=.025);proof=next(v for v in a.proofs if v.model.kind=='ridge_sync');request=FacetRequest(q[0].anchor,f'ent{len(p)+len(c)}',q[0].packet)
    spec=current_cell_spec(proof,0,request);d=width;U=np.vstack((np.eye(2*d),np.column_stack((np.eye(d),-np.eye(d)))))
    return b,s,p,c,q,proof,request,spec,U,coords

class CurrentCellTests(unittest.TestCase):
    def test_equal_bits_triangle_box_actual_current_bounds_full_map(self):
        b,s,p,c,q,proof,req,spec,U,coords=setup();ns=proof.namespace;before=b.dumps();depth=np.full(2,6);bits=np.full(2,4)
        tr=issue_current_triangle(b,namespace=ns,spec=spec,request=req,depths=depth);br=issue_current_precision(b,namespace=ns,spec=spec,request=req,bits=bits)
        self.assertEqual(tr.source,br.source);self.assertEqual(tr.logical_bits,br.logical_bits)
        full=transport_current_full(b,proof,0,(1,2),req);a=transport_current_cell(b,proof,0,(1,2),req,triangle_receipt_wire(tr),'triangle',U,oracle=True);z=transport_current_cell(b,proof,0,(1,2),req,receipt_wire(br),'box',U,oracle=True)
        true=U@np.asarray(full.numerical_target_candidate);target=U@np.r_[coords[1][-len(q)],coords[2][-len(q)]]
        for v in (a,z):
            self.assertEqual(v.status,'numeric_candidate_bounds_only');self.assertEqual(v.model_sha,full.model_sha);self.assertEqual(v.source_calls,1);self.assertEqual(v.support_calls,108);self.assertFalse(v.execution_permitted)
            self.assertTrue(np.all(true>=v.lower)and np.all(true<=v.upper));self.assertTrue(np.any(target<np.asarray(v.lower))or np.any(target>np.asarray(v.upper)))
            self.assertTrue(np.all(np.asarray(v.upper)-v.lower<=np.asarray(v.independent_upper)-v.independent_lower+1e-8))
        self.assertEqual(a.logical_bits,z.logical_bits);self.assertNotEqual(a.cell_binding_sha,z.cell_binding_sha);self.assertNotEqual(a.decision_sha,z.decision_sha);self.assertEqual(b.dumps(),before)

    def test_same_value_query_revision_invalidates_old_cell_not_model(self):
        b,s,p,c,q,proof,req,spec,U,coords=setup();ns=proof.namespace;k=len(p)+len(c)
        old=issue_current_triangle(b,namespace=ns,spec=spec,request=req,depths=np.full(2,6));r=transport_current_cell(b,proof,0,(1,2),req,triangle_receipt_wire(old),'triangle',U)
        b.write(witness('chartA',f'chartA:{k}',f'ent{k}',coords[0][k],f'witness:{k}:0',labels=s[0].labels,source=f'chartA:{k}:0',revision=1),expected_prior=0)
        bad=transport_current_cell(b,proof,0,(1,2),req,triangle_receipt_wire(old),'triangle',U);self.assertEqual(bad.status,'stale_or_unqualified_cell');self.assertEqual(bad.support_calls,0)
        new=issue_current_triangle(b,namespace=ns,spec=spec,request=req,depths=np.full(2,6));z=transport_current_cell(b,proof,0,(1,2),req,triangle_receipt_wire(new),'triangle',U)
        self.assertEqual(old.packet,new.packet);self.assertEqual(r.model_sha,z.model_sha);self.assertNotEqual(r.cell_binding_sha,z.cell_binding_sha);self.assertNotEqual(r.decision_sha,z.decision_sha);self.assertEqual(r.lower,z.lower)

    def test_equal_value_fit_revision_invalidates_map_and_new_binding(self):
        b,s,p,c,q,proof,req,spec,U,coords=setup();ns=proof.namespace;cell=issue_current_triangle(b,namespace=ns,spec=spec,request=req,depths=np.full(2,6));wire=triangle_receipt_wire(cell);old=transport_current_cell(b,proof,0,(1,2),req,wire,'triangle',U)
        b.write(witness('chartA','chartA:0','ent0',coords[0][0],'witness:0:0',labels=s[0].labels,source='chartA:0:0',revision=1),expected_prior=0)
        bad=transport_current_cell(b,proof,0,(1,2),req,wire,'triangle',U);self.assertEqual(bad.status,'stale_support');self.assertEqual(bad.source_calls,1)
        a=fit_sync_hkb(b,s,p,c,tolerance=.025);new=next(v for v in a.proofs if v.model.kind=='ridge_sync');z=transport_current_cell(b,new,0,(1,2),req,wire,'triangle',U)
        self.assertEqual(z.status,'numeric_candidate_bounds_only');self.assertEqual(old.cell_binding_sha,z.cell_binding_sha);self.assertNotEqual(old.model_sha,z.model_sha);self.assertNotEqual(old.decision_sha,z.decision_sha)
        np.testing.assert_allclose(old.lower,z.lower,rtol=0,atol=2e-12)

    def test_wrong_role_time_identity_and_free_depth_refuse(self):
        b,s,p,c,q,proof,req,spec,U,coords=setup();ns=proof.namespace;cell=issue_current_triangle(b,namespace=ns,spec=spec,request=req,depths=np.full(2,6));wire=triangle_receipt_wire(cell)
        for pk in (packet('chartA',f'chartA:{len(p)+len(c)}',time=2),packet('chartA',f'chartA:{len(p)+len(c)}',reverse=True)):
            bad=transport_current_cell(b,proof,0,(1,2),replace(req,packet=pk),wire,'triangle',U);self.assertEqual(bad.status,'query_role_or_scope_mismatch');self.assertEqual(bad.source_calls,0)
        bad=transport_current_cell(b,proof,0,(1,2),replace(req,identity='wrong'),wire,'triangle',U);self.assertEqual(bad.status,'stale_or_unqualified_cell');self.assertEqual(bad.support_calls,0)
        zero=issue_current_triangle(b,namespace=ns,spec=spec,request=req,depths=np.zeros(2,dtype=int));bad=transport_current_cell(b,proof,0,(1,2),req,triangle_receipt_wire(zero),'triangle',U);self.assertEqual(bad.status,'explicit_observed_source_required');self.assertEqual(bad.support_calls,0)

    def test_cold_current_receiver_and_unrelated_held_target_revision(self):
        from ..hkb.body import KnowledgeBody
        b,s,p,c,q,proof,req,spec,U,coords=setup();ns=proof.namespace;cell=issue_current_triangle(b,namespace=ns,spec=spec,request=req,depths=np.full(2,6));wire=triangle_receipt_wire(cell)
        a=transport_current_cell(b,proof,0,(1,2),req,wire,'triangle',U);cold=KnowledgeBody.loads(b.dumps());z=transport_current_cell(cold,proof,0,(1,2),req,wire,'triangle',U)
        self.assertEqual(z.decision_sha,a.decision_sha);self.assertEqual(z.lower,a.lower)
        # Unrelated held target observation is not a map or cell dependency.
        k=len(p)+len(c);b.write(witness('chartC',f'chartC:{k}',f'ent{k}',coords[2][k],f'witness:{k}:0',labels=s[2].labels,source=f'chartC:{k}:0',revision=1,present=False),expected_prior=0)
        z=transport_current_cell(b,proof,0,(1,2),req,wire,'triangle',U);self.assertEqual(z.decision_sha,a.decision_sha)

    def test_actual_near_simplex_raw_boundary_transport(self):
        import json
        from ..hkb.contract import encode
        b,s,p,c,q,proof,req,spec,U,coords=setup();ns=proof.namespace;k=len(p)+len(c)
        # Actual near-simplex weights within HKB tolerance, including a
        # boundary facet. Current map support is untouched; G74 normalizes
        # triangle geometry, transport pads raw-observed normalization error.
        for g in range(2):
            raw=json.loads(witness('chartA',f'chartA:{k}',f'ent{k}',coords[0][k],f'witness:{k}:{g}',labels=s[0].labels,source=f'chartA:{k}:{g}',revision=1))
            raw['after'][s[0].labels[0]]=[0.,.25,.7500000000005]
            b.write(encode(raw),expected_prior=0)
        full=transport_current_full(b,proof,0,(1,2),req);actual=U@np.asarray(full.numerical_target_candidate)
        tr=issue_current_triangle(b,namespace=ns,spec=spec,request=req,depths=np.full(2,12));br=issue_current_precision(b,namespace=ns,spec=spec,request=req,bits=np.full(2,8))
        for codec,wire in (('triangle',triangle_receipt_wire(tr)),('box',receipt_wire(br))):
            r=transport_current_cell(b,proof,0,(1,2),req,wire,codec,U,oracle=True);self.assertEqual(r.status,'numeric_candidate_bounds_only');self.assertTrue(np.all(actual>=r.lower)and np.all(actual<=r.upper))

    def test_downstream_decision_reverified_not_digest_only(self):
        from .current_cell_transport import verify_current_transport_decision
        b,s,p,c,q,proof,req,spec,U,coords=setup();ns=proof.namespace;cell=issue_current_triangle(b,namespace=ns,spec=spec,request=req,depths=np.full(2,6));wire=triangle_receipt_wire(cell)
        old=transport_current_cell(b,proof,0,(1,2),req,wire,'triangle',U)
        self.assertIsNotNone(verify_current_transport_decision(b,proof,0,(1,2),req,wire,'triangle',U,old))
        self.assertIsNone(verify_current_transport_decision(b,proof,0,(1,2),req,wire,'triangle',U,replace(old,lower=(old.lower[0]-1,*old.lower[1:]))))
        self.assertIsNone(verify_current_transport_decision(b,proof,0,(1,2),req,wire,'triangle',U,replace(old,decision_sha='0'*64)))
        b.write(witness('chartA','chartA:0','ent0',coords[0][0],'witness:0:0',labels=s[0].labels,source='chartA:0:0',revision=1),expected_prior=0)
        self.assertIsNone(verify_current_transport_decision(b,proof,0,(1,2),req,wire,'triangle',U,old))
