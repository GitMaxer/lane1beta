"""Controlled HKB local chart support/refusal, exact current proof."""
import json
from hashlib import sha256
from dataclasses import replace
import numpy as np
from ..hkb.body import KnowledgeBody
from .cross_space import extract
from .test_cross_space import witness
from .test_local_bridge import controlled
from .local_bridge_hkb import acquire_local_bridge_hkb,project_local_bridge_current

def run():
    rows=[];revisions=[]
    for seed in (28201,28207,28219):
        b,s,f,c,q,coords,na,nb,nc=controlled(seed,width=8);prior=b.dumps();preds=[]
        for neighborhood in ('voronoi','overlap'):
            for route in ('hard','soft'):
                for residual in ('constant','rank1'):
                    a=acquire_local_bridge_hkb(b,s,(0,1,2),f,c,rank=1,clusters=2,neighborhood=neighborhood,route_mode=route,residual_kind=residual,budget=576,tolerance=.03,minimum_gain=.02)
                    base=dict(seed=seed,neighborhood=neighborhood,route_mode=route,residual=residual,status=a.status,fit_calls=a.hkb_calls,fit_bytes=a.receipt_bytes,fit_ms=a.fit_ms,cal_coverage=a.cal_coverage,cal_gain=a.cal_gain)
                    if a.proof is None:rows.append(base);continue
                    for query in q:
                        v=project_local_bridge_current(b,a.proof,query);assert v.status in ('local_numeric_prediction_only','local_support_refused')
                        cold=project_local_bridge_current(KnowledgeBody.loads(b.dumps()),a.proof,query);assert v.decision_sha==cold.decision_sha and v.prediction==cold.prediction and v.global_fallback==cold.global_fallback
                        if v.status=='local_support_refused':assert not v.prediction and not any(v.local_weights)
                        preds.append((base,a.proof,query,v))
        commit=sha256(repr(tuple((p[0]['neighborhood'],p[0]['route_mode'],p[0]['residual'],p[2].anchor,p[3].prediction,p[3].global_fallback)for p in preds)).encode()).hexdigest()
        audit=extract(b,(replace(s[2],packets=s[2].packets[-len(q):]),)).regions[0]
        for base,p,query,v in preds:
            truth=np.asarray(audit.point(query.anchor).coordinate);err=float(np.max(np.abs(truth-v.prediction)))if v.prediction else None;ge=float(np.max(np.abs(truth-v.global_fallback)))
            rows.append(dict(base,status=v.status,held_local_error=err,held_global_error=ge,local_weights=v.local_weights,active_charts=len(p.model.locals),model_bytes=p.model.model_bytes,current_calls=v.hkb_calls,current_bytes=v.receipt_bytes,decision_sha=v.decision_sha,prediction_commitment=commit,execution_permitted=False))
        assert b.dumps()==prior
        k=na+nb+nc;b.write(witness('chartC',f'chartC:{k}',f'ent{k}',coords[2][k],f'witness:{200+k}:0',labels=s[2].labels,source=f'chartC:{k}:0',revision=1),expected_prior=0)
        unrelated=0
        for _,p,query,v in preds:
            z=project_local_bridge_current(b,p,query);assert z.decision_sha==v.decision_sha;unrelated+=1
        b.write(witness('chartB','chartB:0','ent0',coords[1][0],'witness:0:0',labels=s[1].labels,source='chartB:0:0',revision=1),expected_prior=0)
        stale=0
        for _,p,query,v in preds:
            z=project_local_bridge_current(b,p,query);assert z.status=='stale_support';stale+=1
        revisions.append(dict(seed=seed,unrelated_held_target_exact=unrelated,intermediate_stale=stale))
    return dict(version='goa.local-bridge-hkb.v1',rows=rows,revisions=revisions)
if __name__=='__main__':print(json.dumps(run(),sort_keys=True,allow_nan=False))
