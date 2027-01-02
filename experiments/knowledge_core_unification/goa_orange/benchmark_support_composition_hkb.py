"""Controlled exact typed HKB composition and direct source-local revision."""
import json
from dataclasses import replace
from hashlib import sha256
import numpy as np
from ..hkb.body import KnowledgeBody
from .cross_space import extract
from .test_cross_space import witness
from .test_support_composition import fixture,direct_inventory
from .support_composition_hkb import acquire_composition_hkb,project_composition_current

def run():
    rows=[];revisions=[]
    for seed in (24301,24307,24313):
        for width in (4,8):
            for regime in ('partial','group_skew'):
                b,s,f,c,q,coords,mask=fixture(seed,width,regime);prior=b.dumps();spec,df,dc=direct_inventory(s,f,c)
                entries=[]
                for mode in ('common','independent','matched','matched_budget'):
                    for kind in ('rank','affine','orthogonal'):
                        a=acquire_composition_hkb(b,s,(0,1,2),f,c,mode=mode,kind=kind,tolerance=.03);entries.append((f'chain_{mode}_{kind}',a))
                for kind in ('rank','affine','orthogonal'):
                    d=acquire_composition_hkb(b,spec,(0,2),df,dc,kind=kind,tolerance=.03);entries.append((f'direct_{kind}',d))
                # All query numerical predictions before actual C audit.
                preds=[]
                for name,a in entries:
                    if a.proof is None:
                        rows.append(dict(seed=seed,width=width,regime=regime,model=name,status=a.status,fit_calls=a.hkb_calls,fit_bytes=a.receipt_bytes,fit_groups=a.fit_groups,cal_groups=a.cal_groups,fit_ms=a.fit_ms));continue
                    for query in q[:2]:
                        v=project_composition_current(b,a.proof,query);assert v.status=='numeric_prediction_only';cold=project_composition_current(KnowledgeBody.loads(b.dumps()),a.proof,query);assert v.numerical_target_prediction==cold.numerical_target_prediction and v.pins==cold.pins and v.decision_sha==cold.decision_sha
                        preds.append((name,a,query,v))
                commit=sha256(repr(tuple((name,q.anchor,v.numerical_target_prediction)for name,_,q,v in preds)).encode()).hexdigest()
                audit=extract(b,(replace(s[2],packets=s[2].packets[-len(q):]),)).regions[0]
                for name,a,query,v in preds:
                    truth=np.asarray(audit.point(query.anchor).coordinate);err=float(np.max(np.abs(truth-v.numerical_target_prediction)))
                    rows.append(dict(seed=seed,width=width,regime=regime,model=name,status=v.status,fit_calls=a.hkb_calls,fit_bytes=a.receipt_bytes,fit_groups=a.fit_groups,cal_groups=a.cal_groups,fit_ms=a.fit_ms,map_bytes=a.proof.model.map_bytes,stored_numeric_bytes=a.proof.model.stored_numeric_bytes,
                        fit_coordinate_rows=a.proof.model.observed_rows,common_rows=len(a.proof.model.common_ids),current_calls=v.hkb_calls,current_bytes=v.receipt_bytes,refit_ms=v.refit_ms,held_max_abs_error=err,decision_sha=v.decision_sha,prediction_commitment=commit,execution_permitted=False))
                assert b.dumps()==prior
                # Revise a selected B source only. Exact current direct proof
                # does not inspect B, while chains must requalify and refuse.
                b.write(witness('chartB','chartB:0','ent0',coords[1][0],'witness:0:0',labels=s[1].labels,source='chartB:0:0',revision=1),expected_prior=0)
                chain_stale=direct_exact=0
                for name,a,query,v in preds:
                    q2=project_composition_current(b,a.proof,query)
                    if name.startswith('chain'):assert q2.status=='stale_support';chain_stale+=1
                    else:assert q2.status=='numeric_prediction_only' and q2.numerical_target_prediction==v.numerical_target_prediction and q2.pins==v.pins and q2.decision_sha==v.decision_sha;direct_exact+=1
                revisions.append(dict(seed=seed,width=width,regime=regime,chain_stale=chain_stale,direct_exact=direct_exact))
    return dict(version='goa.support-composition-hkb.v1',rows=rows,revisions=revisions)
if __name__=='__main__':print(json.dumps(run(),sort_keys=True,allow_nan=False))
