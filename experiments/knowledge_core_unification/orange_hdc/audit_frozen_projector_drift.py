import json,sys,hashlib
from pathlib import Path
import numpy as np
import torch
import panel as rp
from native_flat_scope import require,t_sha
BLOCKS={'afferent':(0,64),'history':(64,128),'transition':(128,384),'population':(384,512),'scalar':(512,516)}
def records(path):
    raw=path.read_bytes();x=json.loads(raw);require(x['status']=='complete'and x['root_restored']and x['qualification']=='OBSERVED_FORK','terminal actual frozen projector fork')
    a=x['B_arms']['train_gate_zero'];o=a['observed_score_crossover'];require(o['B1_W_pins']==o['B3_W_pins'],'bit exact actual fixed W')
    panel={q.source_id:q for q in rp.source_panel()};ids=tuple(a['evaluations']['B1']);X=[];Y=[]
    for sid in ids:
        for ph,out in [('B1',X),('B3',Y)]:
            r=a['evaluations'][ph][sid]['rows'][0];v=torch.tensor(r['feature'],dtype=torch.float32);require(v.shape==(516,)and t_sha(v)==r['feature_sha']and r['eventful'],'exact actual observed first native feature');out.append(v.numpy().astype(np.float64))
    train=set(x['A']+x['B']);groups={s:panel[s].key+(panel[s].context.literal,panel[s].operation)for s in ids}
    return raw,x,a,ids,np.stack(X),np.stack(Y),train,groups,o
def cos(a,b):
    z=np.linalg.norm(a)*np.linalg.norm(b)
    return float(a@b/z)if z else None
def run(path):
    raw,x,a,ids,X,Y,train,groups,o=records(path);gkeys=sorted({groups[s]for s in train});means={g:np.mean([X[i]for i,s in enumerate(ids)if s in train and groups[s]==g],axis=0)for g in gkeys}
    # Center four SOURCE slot means, not outcome-label fit.
    M=np.stack([means[k]for k in gkeys]);_,sv,V=np.linalg.svd(M-M.mean(axis=0),full_matrices=False);rank=int(sum(sv>1e-10));Q=V[:rank].T
    out=[];scores={r['source']:r for r in o['rows']}
    for i,s in enumerate(ids):
        d=Y[i]-X[i];n=float(d@d);pr=Q.T@d;row=dict(source=s,train=s in train,cohort='old_retained'if s in x['A']+x['AH']and a['evaluations']['B3'][s]['correct']else 'old_lost'if s in x['A']+x['AH']else 'new',delta_l2=n**.5,feature_cosine=cos(X[i],Y[i]),source_span_delta_fraction=float(pr@pr/n)if n else 0.,blocks={})
        for name,(l,r)in BLOCKS.items():
            z=d[l:r];row['blocks'][name]=dict(delta_l2=float(np.linalg.norm(z)),fraction=float(z@z/n)if n else 0.,cosine=cos(X[i,l:r],Y[i,l:r]))
        r=scores[s];row['full_margin_delta']=r['B3_W1']['margin']-r['B1_W1']['margin'];row['content_gap_delta']=r['B3_W1']['target_minus_other_content']-r['B1_W1']['target_minus_other_content'];row['eos_gap_delta']=r['B3_W1']['target_minus_eos']-r['B1_W1']['target_minus_eos'];row['winner_changed']=r['B3_W1']['winner']!=r['B1_W1']['winner'];out.append(row)
    return dict(status='complete',source_sha=hashlib.sha256(raw).hexdigest(),source_span_rank=rank,source_span_singular_values=sv.tolist(),rows=out,no_counterfactual_output=True)
if __name__=='__main__':Path(sys.argv[2]).write_text(json.dumps(run(Path(sys.argv[1])),indent=2)+'\n')
