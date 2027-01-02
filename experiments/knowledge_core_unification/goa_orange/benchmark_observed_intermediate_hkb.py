"""Actual typed HKB explicit intermediate facet reads vs full direct read."""
from __future__ import annotations
import json
from time import perf_counter
import numpy as np
from .test_observed_span import fixture
from .observed_intermediate_hkb import FacetReadRequest,read_observed_rows,project_with_current_rows
from .observed_span import witness_span_frontier_comparison,hypothetical_scalar_lower_bound
from .test_cross_space import packet,witness

def same_result(a,b):
    return (a.status==b.status and a.projection==b.projection and a.used_observed_coordinates==b.used_observed_coordinates
            and a.pins==b.pins and a.observed_bundle_digest==b.observed_bundle_digest and a.hkb_calls==b.hkb_calls
            and a.plan.coordinate_indices==b.plan.coordinate_indices and np.array_equal(a.plan.exact_coefficients,b.plan.exact_coefficients))

def panel(seed,d,rank):
    b,kw,req,full,x,data=fixture(seed,d);before=b.dumps()
    rng=np.random.default_rng(seed+rank+100*d)
    R=np.linalg.qr(rng.normal(size=(d,rank)))[0].T
    W=rng.normal(size=(d,rank));origin=np.zeros(d)
    full_read=read_observed_rows(b,requests=(full,),**kw)
    partial=read_observed_rows(b,requests=req,**kw)
    assert full_read.status==partial.status=="observed_rows_only"
    # Exact current observed source from full reference, not generated
    # fixture's pre-quantization floating array.
    xobs=np.asarray(full_read.bundle.values)
    u=xobs@R.T
    t0=perf_counter();raws,conds=witness_span_frontier_comparison(R,W,partial.bundle.blocks,(d,))
    raw_plan,plan=raws[0],conds[0]
    plan_ms=1000*(perf_counter()-t0);assert plan.exact_rank==raw_plan.exact_rank==rank
    assert len(plan.coordinate_indices)==len(raw_plan.coordinate_indices)
    selected=tuple(req[i]for i in plan.block_indices)
    selected_read=read_observed_rows(b,requests=selected,**kw)
    raw_read=read_observed_rows(b,requests=tuple(req[i]for i in raw_plan.block_indices),**kw)
    assert selected_read.status==raw_read.status=="observed_rows_only"
    # Explicit read of selected subset, already authorized by caller;
    # all supplied observations requalified, no implied arbitrary sensor.
    p=project_with_current_rows(b,selected_read.bundle,R,W,origin,u,budget=len(plan.coordinate_indices))
    q=project_with_current_rows(b,full_read.bundle,np.zeros((0,d)),W,origin,np.zeros(0),budget=d)
    assert p.status==q.status=="conditional_exact_candidate_only"
    oracle=xobs@W
    err=float(np.max(abs(np.asarray(p.projection.exact_coordinates)-oracle@p.plan.exact_coefficients)))
    direct_err=float(np.max(abs(np.asarray(q.projection.exact_coordinates)-oracle@q.plan.exact_coefficients)))
    assert err<1e-10 and direct_err<1e-10
    # Perturbed inferred overlap: a minimal subset does not necessarily
    # contradict it; actual full observed rows catch the inconsistency.
    u_bad=u+.025
    p_bad=project_with_current_rows(b,selected_read.bundle,R,W,origin,u_bad,budget=len(plan.coordinate_indices))
    raw_bad=project_with_current_rows(b,raw_read.bundle,R,W,origin,u_bad,budget=len(raw_plan.coordinate_indices))
    all_bad=project_with_current_rows(b,partial.bundle,R,W,origin,u_bad,budget=len(plan.coordinate_indices))
    assert all_bad.status=="observed_candidate_conflict"
    bad_err=None if p_bad.projection is None else float(np.linalg.norm(np.asarray(p_bad.projection.exact_coordinates)-oracle@p_bad.plan.exact_coefficients))
    raw_err=None if raw_bad.projection is None else float(np.linalg.norm(np.asarray(raw_bad.projection.exact_coordinates)-oracle@raw_bad.plan.exact_coefficients))
    assert b.dumps()==before
    lower,_=hypothetical_scalar_lower_bound(R,W)
    row=dict(seed=seed,source_width=d,downstream_rank=rank,selected_coordinate_count=len(plan.coordinate_indices),
             selected_facet_blocks=len(plan.block_indices),hypothetical_lower=lower,full_coordinate_count=d,
             plan_candidates=plan.candidates_evaluated,plan_ms=plan_ms,
             actual_selected_read_calls=selected_read.hkb_calls,actual_full_read_calls=full_read.hkb_calls,
             supplied_all_partial_calls=partial.hkb_calls,
             actual_selected_packet_bytes=selected_read.packet_bytes,actual_full_packet_bytes=full_read.packet_bytes,
             actual_selected_frame_bytes=selected_read.frame_bytes,actual_full_frame_bytes=full_read.frame_bytes,
             requalified_selected_calls=p.hkb_calls,requalified_full_calls=q.hkb_calls,
             selected_witness_groups=len(selected_read.bundle.groups),full_witness_groups=len(full_read.bundle.groups),
             exact_conditional_vs_full_error=err,exact_full_error=direct_err,
             perturbed_conditional_status=p_bad.status,perturbed_conditional_error=bad_err,
             perturbed_lexicographic_error=raw_err,lexicographic_inferred_sensitivity=raw_plan.inferred_sensitivity,
             conditioned_inferred_sensitivity=plan.inferred_sensitivity,
             all_observed_conflict_status=all_bad.status,events=[],execution_permitted=False)
    # Unrelated source event never used by bundle.
    labels=kw["chart"].labels
    for j in range(2):
        b.write(witness("mid","unrelated","entity",x[:2],f"unrelated:{j}",labels=(labels[0],),source=f"unrelated:{j}"))
    assert same_result(project_with_current_rows(b,selected_read.bundle,R,W,origin,u,budget=len(plan.coordinate_indices)),p)
    row["events"].append("unrelated_source_exact")
    # Conflicting distinct relation observation of same target facet.
    i=plan.block_indices[0];changed=x[2*i:2*i+2]+.12
    for j in range(2):
        b.write(witness("mid","conflicting","entity",changed,f"conflict:{j}",labels=(labels[i],),source=f"conflict:{j}"))
    opposing=FacetReadRequest(packet("mid","conflicting"),(labels[i],))
    c=read_observed_rows(b,requests=(*selected,opposing),**kw)
    assert c.status=="conflicting_observed_rows";row["events"].append("typed_conflict_refused")
    for j in range(2):
        group,src=data[i,j]
        b.write(witness("mid",f"part{i}","entity",x[2*i:2*i+2]+.02,group,
                        labels=(labels[i],),source=src,revision=1),expected_prior=0)
    stale=project_with_current_rows(b,selected_read.bundle,R,W,origin,u,budget=len(plan.coordinate_indices))
    assert stale.status=="stale_intermediate_rows";row["events"].append("selected_source_revision_stales")
    assert same_result(project_with_current_rows(b,full_read.bundle,np.zeros((0,d)),W,origin,np.zeros(0),budget=d),q)
    row["events"].append("full_direct_observation_unaffected")
    return row

def run():return [panel(seed,d,k)for seed in (619,631,643,659)for d in (8,12)for k in (2,4)]

if __name__=="__main__":
    print(json.dumps(dict(version="goa.observed-intermediate-hkb.v1",rows=run()),sort_keys=True,indent=2))
