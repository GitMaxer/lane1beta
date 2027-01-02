"""Current HKB conjunction decisions vs strong full-source oracle."""
import json
from time import perf_counter
from dataclasses import replace
import numpy as np
from .test_cycle_sync_hkb import fixture
from .cycle_sync_hkb import fit_sync_hkb
from .current_cell_transport import current_cell_spec,transport_current_full
from .current_cross_target_constraints import decide_current_constraints
from ..goa_orange_integration.observed_facet_bounds import FacetRequest
from ..goa_orange_integration.triangular_facet_wire import issue_current_triangle,triangle_receipt_wire
from ..goa_orange_integration.quantized_facet_wire import issue_current_precision,receipt_wire

def case(seed):
    b,s,p,c,q,_,coords=fixture(seed=seed,width=8,held_shift=.04);a=fit_sync_hkb(b,s,p,c,tolerance=.025);proof=next(v for v in a.proofs if v.model.kind=='ridge_sync');model=proof.model
    # Caller task derived exclusively from actual admitted FIT source points.
    fset={v.anchor for v in p};x=np.asarray([v.coordinate for v in proof.support[0].points if v.anchor in fset]);F=np.column_stack(tuple(model.predict(0,i,x)for i in (1,2)));prior=b.dumps();rows=[]
    for i,query in enumerate(q):
        k=len(p)+len(c)+i;req=FacetRequest(query.anchor,f'ent{k}',query.packet);spec=current_cell_spec(proof,0,req);C=np.zeros((2,16));ax=i%4;C[0,ax]=-1;C[1,8+ax]=1;t=np.quantile(F@C.T,.50,axis=0)-.003
        start=perf_counter();full=transport_current_full(b,proof,0,(1,2),req);fullms=1000*(perf_counter()-start);assert full.status=='numeric_candidate_only';truth=bool(np.all(C@np.asarray(full.numerical_target_candidate)<=t));actual=bool(np.all(C@np.r_[coords[1][k],coords[2][k]]<=t))
        for depth in (3,6,12):
            tr=issue_current_triangle(b,namespace=proof.namespace,spec=spec,request=req,depths=np.full(4,depth));br=issue_current_precision(b,namespace=proof.namespace,spec=spec,request=req,bits=np.full(4,2*depth//3));assert tr.logical_bits==br.logical_bits
            for codec,wire in (('triangle',triangle_receipt_wire(tr)),('box',receipt_wire(br))):
                start=perf_counter();z=decide_current_constraints(b,proof,0,(1,2),req,wire,codec,C,t);ms=1000*(perf_counter()-start);assert z.status=='numerical_conjunction_only'
                trn=z.transport;assert trn.model_sha==full.model_sha
                for arm,v in [('joint',z.joint),('independent_chart',z.independent_chart),('independent_interval',z.independent_interval)]:
                    false=(v.status=='all_satisfy' and not truth)or(v.status=='none_satisfy' and truth);assert not false
                    rows.append(dict(seed=seed,held=i,depth=depth,codec=codec,arm=arm,status=v.status,certificate=v.certificate,full_true=truth,actual_true=actual,false_actual=(v.status=='all_satisfy' and not actual)or(v.status=='none_satisfy' and actual),logical_bits=trn.logical_bits,receipt_bytes=len(wire),source_calls=trn.source_calls,support_calls=trn.support_calls,source_bytes=trn.source_bytes,support_bytes=trn.support_bytes,full_source_calls=full.source_calls,full_support_calls=full.support_calls,full_source_bytes=full.source_bytes,full_support_bytes=full.support_bytes,decision_ms=ms,full_ms=fullms,decision_sha=z.decision_sha))
    assert b.dumps()==prior
    return rows

if __name__=='__main__':print(json.dumps(dict(version='goa.current-cross-target-constraint.v1',rows=[r for seed in range(8)for r in case(seed)]),sort_keys=True,allow_nan=False))
