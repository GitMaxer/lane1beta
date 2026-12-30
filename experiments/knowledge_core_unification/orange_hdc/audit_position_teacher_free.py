"""Detached exact observed teacher vs subsequent free physical feature audit."""
import json,sys,hashlib
from pathlib import Path
import numpy as np
import torch
from native_flat_scope import require,t_sha
from audit_frozen_projector_drift import BLOCKS,cos
def vec(values,digest):
    x=torch.tensor(values,dtype=torch.float32);require(x.shape==(516,)and t_sha(x)==digest,'exact actual native feature receipt');return x.numpy().astype(np.float64)
def run(path):
    raw=path.read_bytes();x=json.loads(raw);require(x['status']=='complete'and x['root_restored'],'terminal actual native source owner')
    f=x['post_position_teaching']
    if f['status']=='not_admitted':return dict(status='not_admitted',source_sha=hashlib.sha256(raw).hexdigest())
    require(f['status']=='complete'and f['root_restored'],'terminal actual position teacher fork')
    out=[]
    for arm,a in f['arms'].items():
        for l in a['lessons']:
            sid=l['sid'];credits=l['credit'];native=l['native_status']['token_credit_receipts'];require(len(credits)==len(native),'actual native teacher position count')
            for i,(r,native_r) in enumerate(zip(credits,native)):
                require(r['target']==native_r['target_token_id']and native_r['target_position']==i,'actual ordered native credit target position')
                local=r.get('local');row=dict(arm=arm,source=sid,position=i,prefix=native_r['prefix_ids'],target=r['target'],loss_status=r['loss_status'],actual_local=local is not None,free={})
                if local is None:out.append(row);continue
                y=vec(local['feature'],local['feature_sha']);row.update(teacher_pre_margin=local['pre_margin'],teacher_post_margin=local['post_margin'],teacher_applied_norm=local['applied_norm'])
                for mode,z in a['results'].items():
                    actual=[v for v in z['evaluations'][sid]['rows']if v['position']==i and v['prefix']==native_r['prefix_ids'] and v.get('target')==r['target']]
                    if not actual or not actual[0].get('eventful')or 'feature'not in actual[0]:
                        row['free'][mode]=dict(status='no_observed_matching_free_feature');continue
                    require(len(actual)==1,'unique observed native free decision');v=actual[0];cur=vec(v['feature'],v['feature_sha']);d=cur-y;den=float(d@d)
                    row['free'][mode]=dict(status='observed',feature_cosine=cos(cur,y),delta_l2=den**.5,delta_block_fraction={k:float(d[l:r]@d[l:r]/den)if den else 0. for k,(l,r)in BLOCKS.items()},actual_free_margin=v['target_margin'],teacher_post_minus_free=local['post_margin']-v['target_margin'],actual_free_winner=v['winner'],target_won=v['winner']==row['target'])
                out.append(row)
    return dict(status='complete',source_sha=hashlib.sha256(raw).hexdigest(),rows=out,no_counterfactual_output=True)
if __name__=='__main__':Path(sys.argv[2]).write_text(json.dumps(run(Path(sys.argv[1])),indent=2)+'\n')
