"""Actual HKB typed current source cell → common affine chart maps.

G74 equal-bit receipts, strong simplex-intersected box and full current map.
Exact mapped-coordinate containment separate from authored shifted target.
All actual HKB read calls and canonical receipt bytes independently counted.
"""
from dataclasses import replace
from hashlib import sha256
from time import perf_counter
from unittest.mock import patch
import json
import numpy as np
from .test_cycle_sync_hkb import fixture
from .cycle_sync_hkb import fit_sync_hkb
from .cross_space import extract
from .current_cell_transport import current_cell_spec,transport_current_cell,transport_current_full
from ..hkb.body import KnowledgeBody
from ..hkb.contract import Query
from ..goa_orange_integration.observed_facet_bounds import FacetRequest
from ..goa_orange_integration.triangular_facet_wire import issue_current_triangle,triangle_receipt_wire
from ..goa_orange_integration.quantized_facet_wire import issue_current_precision,receipt_wire


def measured(body,fn):
    original=KnowledgeBody.read;n=bb=ins=0
    def spy(self,raw):
        nonlocal n,bb,ins
        result=original(self,raw)
        if self is body:n+=1;bb+=len(Query.parse(raw).wire())+len(result.wire());ins+=result.inspected
        return result
    start=perf_counter()
    with patch.object(KnowledgeBody,'read',spy):result=fn()
    return result,n,bb,ins,1000*(perf_counter()-start)


def run():
    out=[]
    for seed in (41,43,47,53):
        for width in (4,8):
            b,s,p,c,q,setup,coords=fixture(seed,width,held_shift=.04);before=b.dumps();a=fit_sync_hkb(b,s,p,c,tolerance=.025);proof=next(v for v in a.proofs if v.model.kind=='ridge_sync');ns=proof.namespace
            rng=np.random.default_rng(seed);mixed=rng.normal(size=(8,2*width));mixed/=np.linalg.norm(mixed,axis=1,keepdims=True)
            U=np.vstack((np.eye(2*width),np.column_stack((np.eye(width),-np.eye(width)))/np.sqrt(2.),mixed));arms=[];fulls={}
            for i,v in enumerate(q[:4]):
                request=FacetRequest(v.anchor,f'ent{len(p)+len(c)+i}',v.packet);spec=current_cell_spec(proof,0,request)
                full,fr,fb,fi,fmt=measured(b,lambda:transport_current_full(b,proof,0,(1,2),request));assert full.status=='numeric_candidate_only';assert fr==full.source_calls+full.support_calls and fb==full.source_bytes+full.support_bytes
                fulls[i]=(full,fr,fb,fi,fmt);actual=U@np.asarray(full.numerical_target_candidate)
                for bit in (2,4,8):
                    # Writer-side source cell issuance measured separately.
                    tri,tr,tb,ti,tm=measured(b,lambda:issue_current_triangle(b,namespace=ns,spec=spec,request=request,depths=np.full(width//2,3*bit//2)))
                    box,br,bb,bi,bm=measured(b,lambda:issue_current_precision(b,namespace=ns,spec=spec,request=request,bits=np.full(width//2,bit)))
                    assert tri.source==box.source and tri.logical_bits==box.logical_bits
                    for codec,receipt,wr,wb,wi,wm,wire in (
                        ('triangle',tri,tr,tb,ti,tm,triangle_receipt_wire(tri)),('box',box,br,bb,bi,bm,receipt_wire(box))):
                        assert wr==receipt.source_calls==1 and wb==receipt.source_bytes
                        r,vr,vb,vi,vm=measured(b,lambda:transport_current_cell(b,proof,0,(1,2),request,wire,codec,U,oracle=i==0));assert r.status=='numeric_candidate_bounds_only';assert vr==r.source_calls+r.support_calls and vb==r.source_bytes+r.support_bytes;assert r.model_sha==full.model_sha
                        lo,hi=np.asarray(r.lower),np.asarray(r.upper);assert np.all(actual>=lo)and np.all(actual<=hi)
                        assert np.all(hi-lo<=np.asarray(r.independent_upper)-r.independent_lower+1e-8)
                        arms.append((i,v.anchor,bit,codec,r,wr,wb,wi,wm,vr,vb,vi,vm))
            commit=sha256(json.dumps([(i,b,k,r.decision_sha,r.lower,r.upper)for i,_,b,k,r,*_ in arms],separators=(',',':')).encode()).hexdigest()
            # Target HELD facts never read while fitting or transport;
            # authored shifted query target is a separate actual HKB audit.
            audit=extract(b,tuple(replace(s[i],packets=s[i].packets[-len(q):])for i in (1,2)))
            for i,anchor,bit,codec,r,wr,wb,wi,wm,vr,vb,vi,vm in arms:
                full,fr,fb,fi,fmt=fulls[i];target=np.concatenate(tuple(np.asarray(audit.region(s[j].key).point(anchor).coordinate)for j in (1,2)));truth=U@target;lo,hi=np.asarray(r.lower),np.asarray(r.upper);widths=hi-lo;iw=np.asarray(r.independent_upper)-r.independent_lower
                out.append(dict(seed=seed,width=width,query=i,bit=bit,codec=codec,logical_bits=r.logical_bits,coordinate_wire_bytes=r.coordinate_wire_bytes,receipt_wire_bytes=r.receipt_wire_bytes,
                    cell_binding_sha=r.cell_binding_sha,model_sha=r.model_sha,decision_sha=r.decision_sha,commitment=commit,setup_calls=setup.hkb_calls,fit_calls=a.hkb_calls,fit_bytes=a.receipt_bytes,fit_ms=a.fit_ms,
                    writer_calls=wr,writer_bytes=wb,writer_inspected=wi,writer_ms=wm,receiver_calls=vr,receiver_bytes=vb,receiver_inspected=vi,receiver_ms=vm,
                    full_receiver_calls=fr,full_receiver_bytes=fb,full_receiver_inspected=fi,full_receiver_ms=fmt,full_coordinate_bytes=full.coordinate_bytes,verify_ms=r.verify_ms,refit_ms=r.refit_ms,support_ms=r.support_ms,
                    model_bytes=r.model_bytes,geometry_bytes=r.geometry_bytes,materialized_image_bytes=r.materialized_image_bytes,mapped_contained=len(U),mapped_checks=len(U),oracle_checks=2*len(U)if i==0 else 0,
                    truth_contained=int(np.sum((truth>=lo)&(truth<=hi))),truth_all=bool(np.all((truth>=lo)&(truth<=hi))),target_map_rms=float(np.sqrt(np.mean((target-np.asarray(full.numerical_target_candidate))**2))),
                    mean_axis_width=float(np.mean(widths[:2*width])),mean_mixed_width=float(np.mean(widths[2*width:])),joint_independent_mixed_ratio=float(np.mean(widths[2*width:])/max(np.mean(iw[2*width:]),1e-12)),
                    audit_calls=audit.hkb_calls,audit_bytes=audit.receipt_bytes,execution_permitted=False))
            assert b.dumps()==before
    return out

if __name__=='__main__':print(json.dumps(dict(version='goa.current-cell-transport.v1',rows=run()),indent=2,sort_keys=True,allow_nan=False))
