"""Exact observed coordinate witness spans, conflict and current HKB proof."""
import unittest
from dataclasses import replace
import numpy as np
from ..hkb.body import KnowledgeBody
from ..hkb.contract import LABELS
from .cross_space import RegionSpec,Receipt
from .test_cross_space import packet,witness
from .observed_span import select_witness_span,witness_span_frontier,witness_span_frontier_comparison,prefix_witness_span,hypothetical_scalar_lower_bound,project_observed_span
from .observed_intermediate_hkb import FacetReadRequest,read_observed_rows,project_with_current_rows

def fixture(seed=42,d=6):
    rng=np.random.default_rng(seed);labels=tuple(LABELS[:d//2]);x=rng.uniform(-.08,.08,d)
    ident="entity";origins=tuple(f"part{i}"for i in range(len(labels)))
    b=KnowledgeBody(f"mid-observed-{seed}",(ident,*origins,"full","conflicting","unrelated"),{"loc":("observer","object")})
    data={};requests=[]
    for i,origin in enumerate(origins):
        for j in range(2):
            group=f"mid:{i}:{j}";src=f"{origin}:{j}"
            b.write(witness("mid",origin,ident,x[2*i:2*i+2],group,labels=(labels[i],),source=src))
            data[i,j]=(group,src)
        requests.append(FacetReadRequest(packet("mid",origin),(labels[i],)))
    for j in range(2):
        b.write(witness("mid","full",ident,x,f"full:{j}",labels=labels,source=f"full:{j}"))
    full=FacetReadRequest(packet("mid","full"),labels)
    chart=RegionSpec("mid","scope","mid",1,labels,tuple(r.packet for r in requests)+(full.packet,packet("mid","conflicting")))
    kwargs=dict(namespace=b._owner.namespace,chart=chart,expected_anchor=b._anchors[ident].digest,
                expected_identity=ident,expected_roles=("loc","observer","object"))
    return b,kwargs,tuple(requests),full,x,data

class SpanMathTests(unittest.TestCase):
    def test_same_cost_conditioning_avoids_amplification(self):
        R=np.array([[1.,.01]]);R/=np.linalg.norm(R);W=np.eye(2)
        raw,cond=witness_span_frontier_comparison(R,W,((0,),(1,)),(1,))
        a,b=raw[0],cond[0]
        self.assertEqual(a.exact_rank,b.exact_rank);self.assertEqual(a.coordinate_indices,(0,));self.assertEqual(b.coordinate_indices,(1,))
        self.assertGreater(a.inferred_sensitivity,50*b.inferred_sensitivity)
        y=np.array([.5,.4]);u=y@R.T+.01
        p=project_observed_span(R,W,np.zeros(2),u,a.coordinate_indices,y[list(a.coordinate_indices)],a)
        q=project_observed_span(R,W,np.zeros(2),u,b.coordinate_indices,y[list(b.coordinate_indices)],b)
        self.assertGreater(np.linalg.norm(np.asarray(p.exact_coordinates)-y@W@a.exact_coefficients),50*np.linalg.norm(np.asarray(q.exact_coordinates)-y@W@b.exact_coefficients))

    def test_exact_minimum_nonprefix_and_hypothetical_lower(self):
        R=np.eye(4)[:1];W=np.array([[1.,0.],[0.,0.],[1.,0.],[0.,1.]])
        blocks=((0,),(1,),(2,),(3,))
        p=select_witness_span(R,W,blocks,budget=2)
        self.assertEqual(p.coordinate_indices,(2,3));self.assertEqual(p.exact_rank,2)
        self.assertLess(prefix_witness_span(R,W,blocks,budget=2).exact_rank,2)
        self.assertEqual(hypothetical_scalar_lower_bound(R,W)[0],2)
        frontier=witness_span_frontier(R,W,blocks,(0,1,2,3,4))
        self.assertEqual(tuple(p.exact_rank for p in frontier),(0,1,2,2,2))
        u=np.array([.2]);y=np.array([.2,.9,.3,.4])
        z=project_observed_span(R,W,np.zeros(4),u,p.coordinate_indices,y[list(p.coordinate_indices)],p)
        self.assertEqual(z.status,"conditional_exact_candidate_only")
        np.testing.assert_allclose(z.exact_coordinates,y@W@p.exact_coefficients,atol=1e-12)

    def test_unknown_remains_and_conflicting_redundant_observation(self):
        R=np.eye(3)[:1];W=np.eye(3)
        p=select_witness_span(R,W,((0,),(1,),(2,)),budget=1)
        self.assertEqual(p.exact_rank,2);self.assertEqual(p.unknown_downstream_rank,1)
        # Explicit all-coordinate prefix contains an actual contradiction
        # on previously inferred e1. Cannot rescue it with other rows.
        q=prefix_witness_span(R,W,((0,),(1,),(2,)),budget=3)
        bad=project_observed_span(R,W,np.zeros(3),np.array([.2]),q.coordinate_indices,np.array([9.,.3,.4]),q)
        self.assertEqual(bad.status,"observed_candidate_conflict")
        fake=replace(p,exact_coefficients=-p.exact_coefficients)
        bad=project_observed_span(R,W,np.zeros(3),np.array([.2]),p.coordinate_indices,np.array([.3]),fake)
        self.assertEqual(bad.status,"wrong_observed_span_plan")

class HKBObservedTests(unittest.TestCase):
    def test_actual_facets_observed_only_and_full_read_control(self):
        b,kw,req,full,x,data=fixture()
        before=b.dumps();r=read_observed_rows(b,requests=req,**kw);q=read_observed_rows(b,requests=(full,),**kw)
        self.assertEqual(r.status,"observed_rows_only");self.assertEqual(q.status,"observed_rows_only")
        self.assertEqual(r.hkb_calls,3);self.assertEqual(q.hkb_calls,1)
        np.testing.assert_allclose(r.bundle.values,x,atol=1e-15)
        self.assertEqual(len(r.bundle.groups),6)
        R=np.eye(len(x))[:2];W=np.eye(len(x))[:,[3,5]]
        p=project_with_current_rows(b,r.bundle,R,W,np.zeros(len(x)),x@R.T,budget=4)
        self.assertEqual(p.status,"conditional_exact_candidate_only")
        self.assertEqual(p.hkb_calls,3) # all supplied reads requalified
        self.assertEqual(p.plan.exact_rank,2)
        np.testing.assert_allclose(p.projection.exact_coordinates,x@W@p.plan.exact_coefficients,atol=1e-12)
        direct=project_with_current_rows(b,q.bundle,np.zeros((0,len(x))),W,np.zeros(len(x)),np.zeros(0),budget=6)
        self.assertEqual(direct.hkb_calls,1);self.assertEqual(direct.plan.exact_rank,2)
        self.assertEqual(b.dumps(),before)

    def test_wrong_role_hidden_facets_and_forged_association(self):
        b,kw,req,full,x,data=fixture();good=read_observed_rows(b,requests=req,**kw)
        wrong=dict(kw,expected_roles=("loc","object","observer"))
        bad=read_observed_rows(b,requests=req,**wrong)
        self.assertEqual(bad.status,"wrong_intermediate_roles");self.assertEqual(bad.hkb_calls,0)
        hidden=FacetReadRequest(full.packet,(full.labels[0],))
        bad=read_observed_rows(b,requests=(hidden,),**kw)
        self.assertEqual(bad.status,"intermediate_facet_scope_mismatch")
        r=good.bundle.receipts[0];forged=Receipt(r.packet,replace(r.frame,inspected=r.frame.inspected+1))
        bundle=replace(good.bundle,receipts=(forged,*good.bundle.receipts[1:]))
        self.assertEqual(project_with_current_rows(b,bundle,np.eye(len(x))[:2],np.eye(len(x)),np.zeros(len(x)),x[:2],budget=4).status,"stale_intermediate_rows")

    def test_conflict_unselected_rows_and_stale_owner(self):
        b,kw,req,full,x,data=fixture();r=read_observed_rows(b,requests=req,**kw)
        R=np.eye(len(x))[:2];W=np.eye(len(x))[:,[3,5]]
        # Already observed e1 contradicts candidate even if minimal
        # arithmetic plan would not select it.
        p=project_with_current_rows(b,r.bundle,R,W,np.zeros(len(x)),x@R.T+1.,budget=4)
        self.assertEqual(p.status,"observed_candidate_conflict");self.assertIsNone(p.projection)
        clone=KnowledgeBody.restore(b.snapshot())
        self.assertEqual(project_with_current_rows(clone,r.bundle,R,W,np.zeros(len(x)),x@R.T,budget=4).status,"foreign_owner_namespace")
        # Actual typed opposing observed row from another origin.
        for j in range(2):
            b.write(witness("mid","conflicting","entity",x[:2]+.12,f"conflict:{j}",labels=req[0].labels,source=f"conflict:{j}"))
        conflict=FacetReadRequest(packet("mid","conflicting"),req[0].labels)
        self.assertEqual(read_observed_rows(b,requests=(req[0],conflict),**kw).status,"conflicting_observed_rows")
        # Source-only revision of actual packet invalidates old row proof.
        for j in range(2):
            group,src=data[1,j]
            b.write(witness("mid","part1","entity",x[2:4]+.02,group,labels=req[1].labels,source=src,revision=1),expected_prior=0)
        self.assertEqual(project_with_current_rows(b,r.bundle,R,W,np.zeros(len(x)),x@R.T,budget=4).status,"stale_intermediate_rows")
