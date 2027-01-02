"""Controlled HKB source-only shared plan, selected target reads, exact proof."""
import json
from hashlib import sha256
from dataclasses import replace
import numpy as np
from ..hkb.body import KnowledgeBody
from .cross_space import extract
from .test_cross_space import witness
from .test_shared_anchor_acquisition import controlled
from .test_support_composition import direct_inventory
from .shared_anchor_hkb import acquire_shared_plan_hkb,bind_shared_composition_hkb,project_shared_composition_current
from .support_composition_hkb import acquire_composition_hkb,project_composition_current

def run():
    rows=[];revisions=[]
    for seed in (25201,25219,25229):
        for width in (4,8):
            b,s,f,c,q,coords,can=controlled(seed,width);prior=b.dumps();entries=[];preds=[]
            for strategy in ('first','balanced','medoid','dopt','maxmin','uniform'):
                p=acquire_shared_plan_hkb(b,s[0],can,strategy=strategy,seed=seed);assert p.status=='source_plan_only'
                chosen=tuple(v for v in f if v.anchor in p.proof.plan.selected)
                route=(0,1,2);a=bind_shared_composition_hkb(b,p.proof,s,route,chosen,c,kind='affine',tolerance=.03)
                ds,df,dc=direct_inventory(s,chosen,c);d=bind_shared_composition_hkb(b,p.proof,ds,(0,2),df,dc,kind='affine',tolerance=.03)
                for name,model,rt in ((strategy+'_chain',a,route),(strategy+'_direct',d,(0,2))):
                    base=dict(seed=seed,width=width,model=name,status=model.status,plan_selected=len(chosen),source_candidate_calls=p.hkb_calls,source_candidate_bytes=p.receipt_bytes,plan_requal_calls=model.plan_calls,plan_requal_bytes=model.plan_receipt_bytes,
                        composition_fit_calls=model.composition_calls,composition_fit_bytes=model.composition_receipt_bytes,b_selected=len(chosen)if len(rt)==3 else 0,c_selected=len(chosen),selection_coverage=p.proof.plan.coverage_rms,selection_logdet=p.proof.plan.logdet,selection_sha=p.proof.plan.selection_sha)
                    if model.proof is None:rows.append(base);continue
                    for query in q[:2]:
                        v=project_shared_composition_current(b,model.proof,query);assert v.status=='planned_numeric_prediction_only'
                        cold=project_shared_composition_current(KnowledgeBody.loads(b.dumps()),model.proof,query);assert v.decision_sha==cold.decision_sha and v.projection.numerical_target_prediction==cold.projection.numerical_target_prediction
                        preds.append((base,model.proof,query,v,rt));entries.append((model.proof,query,v,rt))
            # Strong full source-map controls, no selection stage.
            full=[]
            for name,sp,rt,ff,cc in [('full_chain',s,(0,1,2),f,c),('full_direct',*direct_inventory(s,f,c)[:1],(0,2),*direct_inventory(s,f,c)[1:])]:
                a=acquire_composition_hkb(b,sp,rt,ff,cc,tolerance=.03)
                for query in q[:2]:
                    if not a.proof:continue
                    v=project_composition_current(b,a.proof,query);assert v.status=='numeric_prediction_only';full.append((name,a,query,v,rt))
            commit=sha256(repr(tuple((p[0]['model'],p[2].anchor,p[3].projection.numerical_target_prediction)for p in preds)+tuple((p[0],p[2].anchor,p[3].numerical_target_prediction)for p in full)).encode()).hexdigest()
            audit=extract(b,(replace(s[2],packets=s[2].packets[-len(q):]),)).regions[0]
            for base,proof,query,v,rt in preds:
                err=float(np.max(np.abs(np.asarray(audit.point(query.anchor).coordinate)-v.projection.numerical_target_prediction)))
                rows.append(dict(base,status=v.status,current_plan_calls=v.plan_calls,current_composition_calls=v.composition_calls,current_plan_bytes=v.plan_receipt_bytes,current_composition_bytes=v.composition_receipt_bytes,
                    held_error=err,decision_sha=v.decision_sha,prediction_commitment=commit,execution_permitted=False))
            for name,a,query,v,rt in full:
                err=float(np.max(np.abs(np.asarray(audit.point(query.anchor).coordinate)-v.numerical_target_prediction)))
                rows.append(dict(seed=seed,width=width,model=name,status=v.status,plan_selected=len(f),source_candidate_calls=0,source_candidate_bytes=0,plan_requal_calls=0,plan_requal_bytes=0,composition_fit_calls=a.hkb_calls,composition_fit_bytes=a.receipt_bytes,
                    b_selected=len(f)if len(rt)==3 else 0,c_selected=len(f),current_plan_calls=0,current_composition_calls=v.hkb_calls,current_plan_bytes=0,current_composition_bytes=v.receipt_bytes,held_error=err,decision_sha=v.decision_sha,prediction_commitment=commit,execution_permitted=False))
            assert b.dumps()==prior
            # One selected/unselected target revision across the strategies.
            b.write(witness('chartB','chartB:0','ent0',coords[1][0],'witness:0:0',labels=s[1].labels,source='chartB:0:0',revision=1),expected_prior=0)
            stale=unrelated=0
            for proof,query,v,rt in entries:
                z=project_shared_composition_current(b,proof,query)
                if len(rt)==3 and f[0].anchor in proof.plan.plan.selected:assert z.status=='stale_support';stale+=1
                else:assert z.status=='planned_numeric_prediction_only' and z.decision_sha==v.decision_sha;unrelated+=1
            # Candidate A scope is selection evidence even for unselected row.
            b.write(witness('chartA','chartA:0','ent0',coords[0][0],'witness:0:0',labels=s[0].labels,source='chartA:0:0',revision=1),expected_prior=0)
            stale_plan=0
            for proof,query,v,rt in entries:
                z=project_shared_composition_current(b,proof,query);assert z.status=='stale_candidate_scope' and z.composition_calls==0;stale_plan+=1
            revisions.append(dict(seed=seed,width=width,selected_target_stale=stale,unrelated_target_exact=unrelated,source_plan_stale_zero_target_reads=stale_plan))
    return dict(version='goa.shared-anchor-hkb.v1',rows=rows,revisions=revisions)
if __name__=='__main__':print(json.dumps(run(),sort_keys=True,allow_nan=False))
