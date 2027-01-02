"""Controlled HKB actual measured B span and current latent bridge."""
import json
from hashlib import sha256
from dataclasses import replace
import numpy as np
from ..hkb.body import KnowledgeBody
from .cross_space import extract
from .test_cross_space import witness
from .test_shared_latent_bridge import controlled
from .shared_latent_hkb import acquire_shared_latent_hkb,project_shared_latent_current

def run():
    rows=[];revisions=[]
    for seed in (27301,27307,27313):
        for width in (4,8):
            for nonoverlap in (False,True):
                b,s,f,c,q,coords,na,nb,nc=controlled(seed,width,nonoverlap);prior=b.dumps();preds=[]
                for kind in ('pooled_pca','whitened_sum','overlap_harmonic'):
                    for rank in (1,2,3):
                        a=acquire_shared_latent_hkb(b,s,(0,1,2),f,c,kind=kind,rank=rank,tolerance=.03)
                        base=dict(seed=seed,width=width,nonoverlap=nonoverlap,kind=kind,rank=rank,status=a.status,fit_calls=a.hkb_calls,fit_bytes=a.receipt_bytes,fit_ms=a.fit_ms)
                        if not a.proof:rows.append(base);continue
                        assert not nonoverlap;assert a.proof.model.measured_support_rank==2
                        for query in q[:2]:
                            v=project_shared_latent_current(b,a.proof,query);assert v.status=='latent_numeric_prediction_only'
                            cold=project_shared_latent_current(KnowledgeBody.loads(b.dumps()),a.proof,query);assert cold.decision_sha==v.decision_sha and cold.prediction==v.prediction
                            preds.append((base,a.proof,query,v))
                commit=sha256(repr(tuple((p[0]['kind'],p[0]['rank'],p[2].anchor,p[3].prediction)for p in preds)).encode()).hexdigest()
                audit=extract(b,(replace(s[2],packets=s[2].packets[-len(q):]),)).regions[0]
                for base,p,query,v in preds:
                    err=float(np.max(np.abs(np.asarray(audit.point(query.anchor).coordinate)-v.prediction)))
                    rows.append(dict(base,status=v.status,held_error=err,measured_support_rank=p.model.measured_support_rank,overlap_min=p.model.overlap_min,overlap_condition=p.model.overlap_condition,
                        model_bytes=p.model.model_bytes,retained_numeric_bytes=p.model.retained_numeric_bytes,current_calls=v.hkb_calls,current_bytes=v.receipt_bytes,latent_rank=v.latent_rank,unknown_B_complement=v.unknown_B_complement,decision_sha=v.decision_sha,prediction_commitment=commit,execution_permitted=False))
                assert b.dumps()==prior
                k=na+nb+nc;b.write(witness('chartC',f'chartC:{k}',f'ent{k}',coords[2][k],f'witness:{200+k}:0',labels=s[2].labels,source=f'chartC:{k}:0',revision=1),expected_prior=0)
                unrelated=0
                for _,p,query,v in preds:
                    z=project_shared_latent_current(b,p,query);assert z.status=='latent_numeric_prediction_only' and z.decision_sha==v.decision_sha;unrelated+=1
                b.write(witness('chartB','chartB:0','ent0',coords[1][0],'witness:0:0',labels=s[1].labels,source='chartB:0:0',revision=1),expected_prior=0)
                stale=0
                for _,p,query,v in preds:
                    z=project_shared_latent_current(b,p,query);assert z.status=='stale_support';stale+=1
                revisions.append(dict(seed=seed,width=width,nonoverlap=nonoverlap,unrelated_held_target_exact=unrelated,intermediate_stale=stale))
    return dict(version='goa.shared-latent-hkb.v1',rows=rows,revisions=revisions)
if __name__=='__main__':print(json.dumps(run(),sort_keys=True,allow_nan=False))
