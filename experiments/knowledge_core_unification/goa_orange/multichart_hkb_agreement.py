"""Actual HKB typed agreement boundary (candidate only).

Requires independently CAL-qualified same-support A/B/equal-fusion proofs.
Uses strict existing exact-current requalification for each proof (charged
three times; no hidden sharing). Missing/mismatched typed source is refused,
no numeric fallback substituted for unavailable HKB proof.
"""
from __future__ import annotations
from dataclasses import dataclass,field
import numpy as np
from .multichart_hkb import MultiMapProof,MultiQuery,project_multichart_batch_current
from .multichart_agreement import compact_agreement,calibrate_gate,AgreementGate,AgreementReading
from .exact_scope import exact_region_equal

@dataclass(frozen=True)
class HKBComparison:
    status:str
    gate:AgreementGate|None=None
    rows:tuple[AgreementReading,...]=()
    roles:tuple=()
    pins:tuple=()
    hkb_calls:int=0
    hkb_inspected:int=0
    refit_ms:float=0.
    execution_permitted:bool=field(default=False,init=False)


def _same_scope(a,b):
    if type(a)is not MultiMapProof or type(b)is not MultiMapProof:return False
    return (a.namespace==b.namespace and a.fit_anchors==b.fit_anchors and a.cal_anchors==b.cal_anchors and a.caller_groups==b.caller_groups
            and a.fit_components==b.fit_components and a.cal_components==b.cal_components and a.rank==b.rank and a.tolerance==b.tolerance and a.min_coverage==b.min_coverage
            and len(a.source_support)==len(b.source_support)==2 and all(exact_region_equal(x,y)for x,y in zip(a.source_support,b.source_support,strict=True))
            and exact_region_equal(a.target_support,b.target_support))


def compare_hkb_agreement_current(body,proof_a,proof_b,proof_fusion,queries,*,coverage=.5):
    if (not _same_scope(proof_a,proof_b)or not _same_scope(proof_a,proof_fusion)or proof_a.model_name!='single_A' or proof_b.model_name!='single_B'
        or proof_fusion.model_name!='fusion_equal' or type(queries)is not tuple or not queries or any(type(q)is not MultiQuery for q in queries)):
        return HKBComparison('agreement_unqualified_or_scope_mismatch')
    results=[];calls=ins=0;refit=0.
    for proof in (proof_a,proof_b,proof_fusion):
        q=project_multichart_batch_current(body,proof,queries);calls+=q.hkb_calls;ins+=q.hkb_inspected;refit+=q.refit_ms
        if q.status!='candidate_only':return HKBComparison(q.status,hkb_calls=calls,hkb_inspected=ins,refit_ms=refit)
        results.append(q)
    op=compact_agreement(proof_a.model,proof_b.model);anchors=proof_a.cal_anchors;g=np.asarray(proof_a.cal_components)
    # Sources and target support were just requalified exactly. Independent
    # CAL data only, no query target read or new target content.
    A,B,Y=(np.asarray([r.point(k).coordinate for k in anchors])for r in (*proof_a.source_support,proof_a.target_support))
    a,b,f=op.pair(A,B);ct=op.target_overlap(Y);gate=calibrate_gate(np.mean((a-b)**2,axis=1),np.mean((f-ct)**2,axis=1),g,name='discrepancy',coverage=coverage)
    out=[];roles=[];pins=[]
    for x,y,z in zip(*(q.points for q in results),strict=True):
        a=np.asarray(x.overlap);b=np.asarray(y.overlap);f=.5*(a+b);disc=float(np.mean((a-b)**2))
        if not np.allclose(f,z.overlap,rtol=0,atol=2e-14):return HKBComparison('fusion_overlap_mismatch',gate,hkb_calls=calls,hkb_inspected=ins,refit_ms=refit)
        if not gate.active:row=AgreementReading('gate_not_calibrated',discrepancy=disc)
        elif disc>gate.threshold:row=AgreementReading('numerical_discrepancy_refused',discrepancy=disc)
        else:row=AgreementReading('agreement_candidate_only',tuple(map(float,f)),op.unknown_rank,(0,1),disc)
        out.append(row);roles.append(tuple(sorted(set(x.roles)|set(y.roles)|set(z.roles))));pins.append(tuple(sorted(set(x.pins)|set(y.pins)|set(z.pins))))
    return HKBComparison('agreement_evaluated'if gate.active else 'gate_not_calibrated',gate,tuple(out),tuple(roles),tuple(pins),calls,ins,refit)
