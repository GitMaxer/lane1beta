"""Controlled HKB disjoint actual-group bridge qualification and revision."""
import json
from hashlib import sha256
from dataclasses import replace
import numpy as np
from ..hkb.body import KnowledgeBody
from .cross_space import extract
from .test_cross_space import witness
from .test_disjoint_bridge import controlled
from .disjoint_bridge_hkb import acquire_disjoint_bridge_hkb,project_disjoint_bridge_current

def run():
    rows=[];revisions=[]
    for seed in (26201,26209,26219):
        for width in (4,8):
            b,s,f,c,q,coords,na,nb,nc=controlled(seed,width);prior=b.dumps();preds=[]
            for kind in ('rank','affine','orthogonal'):
                a=acquire_disjoint_bridge_hkb(b,s,(0,1,2),f,c,kind=kind,tolerance=.03)
                base=dict(seed=seed,width=width,kind=kind,status=a.status,fit_calls=a.hkb_calls,fit_bytes=a.receipt_bytes,fit_ms=a.fit_ms)
                if a.proof is None:rows.append(base);continue
                for query in q[:2]:
                    v=project_disjoint_bridge_current(b,a.proof,query);assert v.status=='disjoint_numeric_prediction_only'
                    cold=project_disjoint_bridge_current(KnowledgeBody.loads(b.dumps()),a.proof,query);assert cold.decision_sha==v.decision_sha and cold.projection.numerical_target_prediction==v.projection.numerical_target_prediction
                    preds.append((base,a.proof,query,v))
            commit=sha256(repr(tuple((p[0]['kind'],p[2].anchor,p[3].projection.numerical_target_prediction)for p in preds)).encode()).hexdigest()
            audit=extract(b,(replace(s[2],packets=s[2].packets[-len(q):]),)).regions[0]
            for base,proof,query,v in preds:
                err=float(np.max(np.abs(np.asarray(audit.point(query.anchor).coordinate)-v.projection.numerical_target_prediction)))
                rows.append(dict(base,status=v.status,held_error=err,fit_AB_anchors=len(proof.anchor_sets[0]),fit_BC_anchors=len(proof.anchor_sets[1]),fit_AB_declared_groups=len(proof.declared_groups[0]),fit_BC_declared_groups=len(proof.declared_groups[1]),direct_fit_anchors=0,
                    current_calls=v.hkb_calls,current_bytes=v.receipt_bytes,model_bytes=proof.composition.model.map_bytes,decision_sha=v.decision_sha,prediction_commitment=commit,execution_permitted=False))
            assert b.dumps()==prior
            # Held target-only revision never read by actual current source query.
            k=na+nb+nc;b.write(witness('chartC',f'chartC:{k}',f'ent{k}',coords[2][k],f'witness:{200+k}:0',labels=s[2].labels,source=f'chartC:{k}:0',revision=1),expected_prior=0)
            unrelated=0
            for _,p,q,v in preds:
                z=project_disjoint_bridge_current(b,p,q);assert z.status=='disjoint_numeric_prediction_only' and z.decision_sha==v.decision_sha;unrelated+=1
            # Intermediate support revision invalidates exact ordered bridge.
            b.write(witness('chartB','chartB:0','ent0',coords[1][0],'witness:0:0',labels=s[1].labels,source='chartB:0:0',revision=1),expected_prior=0)
            stale=0
            for _,p,q,v in preds:
                z=project_disjoint_bridge_current(b,p,q);assert z.status=='stale_support';stale+=1
            revisions.append(dict(seed=seed,width=width,unrelated_held_target_exact=unrelated,intermediate_stale=stale))
    return dict(version='goa.disjoint-bridge-hkb.v1',rows=rows,revisions=revisions)
if __name__=='__main__':print(json.dumps(run(),sort_keys=True,allow_nan=False))
