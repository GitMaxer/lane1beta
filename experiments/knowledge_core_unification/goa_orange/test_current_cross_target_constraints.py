from dataclasses import replace
import unittest
import numpy as np
from .test_current_cell_transport import setup
from .test_cross_space import witness
from .current_cell_transport import transport_current_full
from .current_cross_target_constraints import decide_current_constraints,verify_current_constraint_decision
from ..goa_orange_integration.triangular_facet_wire import issue_current_triangle,triangle_receipt_wire
from ..goa_orange_integration.quantized_facet_wire import issue_current_precision,receipt_wire

class CurrentConstraintTests(unittest.TestCase):
    def test_strict_current_decisions_and_stale_scope(self):
        b,s,p,c,q,proof,req,spec,U,coords=setup();ns=proof.namespace;k=len(p)+len(c);prior=b.dumps()
        C=np.vstack((U[:2],-U[4:6]));t=np.full(4,.005)
        full=transport_current_full(b,proof,0,(1,2),req);actual=np.asarray(full.numerical_target_candidate);truth=np.all(C@actual<=t)
        tr=issue_current_triangle(b,namespace=ns,spec=spec,request=req,depths=np.full(2,6));br=issue_current_precision(b,namespace=ns,spec=spec,request=req,bits=np.full(2,4))
        for codec,w in (('triangle',triangle_receipt_wire(tr)),('box',receipt_wire(br))):
            a=decide_current_constraints(b,proof,0,(1,2),req,w,codec,C,t)
            self.assertEqual(a.status,'numerical_conjunction_only')
            self.assertEqual(a.transport.source_calls,1);self.assertEqual(a.transport.support_calls,108);self.assertFalse(a.execution_permitted)
            for d in (a.joint,a.independent_chart,a.independent_interval):
                if d.status=='all_satisfy':self.assertTrue(truth)
                if d.status=='none_satisfy':self.assertFalse(truth)
            self.assertIsNotNone(verify_current_constraint_decision(b,proof,0,(1,2),req,w,codec,C,t,a))
            self.assertIsNone(verify_current_constraint_decision(b,proof,0,(1,2),req,w,codec,C,t+.001,a))
            self.assertIsNone(verify_current_constraint_decision(b,proof,0,(1,2),req,w,codec,C,t,replace(a,decision_sha='0'*64)))
            bad=replace(a.transport,lower=(a.transport.lower[0]-.01,*a.transport.lower[1:]));self.assertIsNone(verify_current_constraint_decision(b,proof,0,(1,2),req,w,codec,C,t,replace(a,transport=bad)))
        self.assertEqual(b.dumps(),prior)
        b.write(witness('chartA','chartA:0','ent0',coords[0][0],'witness:0:0',labels=s[0].labels,source='chartA:0:0',revision=1),expected_prior=0)
        self.assertEqual(decide_current_constraints(b,proof,0,(1,2),req,triangle_receipt_wire(tr),'triangle',C,t).status,'stale_support')
    def test_invalid_queries_and_thresholds(self):
        b,s,p,c,q,proof,req,spec,U,coords=setup();ns=proof.namespace
        tr=issue_current_triangle(b,namespace=ns,spec=spec,request=req,depths=np.full(2,6));w=triangle_receipt_wire(tr)
        self.assertEqual(decide_current_constraints(b,proof,0,(1,2),req,w,'triangle',U[:2],[0.,np.nan]).status,'invalid_constraints')
        self.assertEqual(decide_current_constraints(b,proof,0,(1,2),replace(req,identity='wrong'),w,'triangle',U[:2],[0.,0.]).status,'stale_or_unqualified_cell')

    def test_equal_value_query_source_revision_and_cold(self):
        from ..hkb.body import KnowledgeBody
        b,s,p,c,q,proof,req,spec,U,coords=setup();ns=proof.namespace;k=len(p)+len(c);C=U[:2];t=np.full(2,.005)
        tr=issue_current_triangle(b,namespace=ns,spec=spec,request=req,depths=np.full(2,6));w=triangle_receipt_wire(tr);a=decide_current_constraints(b,proof,0,(1,2),req,w,'triangle',C,t)
        self.assertIsNotNone(verify_current_constraint_decision(KnowledgeBody.loads(b.dumps()),proof,0,(1,2),req,w,'triangle',C,t,a))
        b.write(witness('chartC',f'chartC:{k}',f'ent{k}',coords[2][k],f'witness:{k}:0',labels=s[2].labels,source=f'chartC:{k}:0',revision=1),expected_prior=0)
        self.assertIsNotNone(verify_current_constraint_decision(b,proof,0,(1,2),req,w,'triangle',C,t,a))
        b.write(witness('chartA',f'chartA:{k}',f'ent{k}',coords[0][k],f'witness:{k}:0',labels=s[0].labels,source=f'chartA:{k}:0',revision=1),expected_prior=0)
        self.assertEqual(decide_current_constraints(b,proof,0,(1,2),req,w,'triangle',C,t).status,'stale_or_unqualified_cell')
