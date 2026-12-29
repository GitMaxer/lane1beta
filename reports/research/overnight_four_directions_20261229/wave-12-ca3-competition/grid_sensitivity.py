"""Detached policy-specific old/new relay geometry using observed actual q replay.
No mutation of native EC/DG owner; no claim old addresses remain compatible.
"""
import argparse,json
from pathlib import Path
import torch
from ziwago.config import HippocampusCfg
from ziwago.memory.hippocampus import Hippocampus
from competition import bipolar,pre_score
from probe import sha
POLICIES=[('native',1.,5),('grid075',.75,5),('grid05',.5,5),('grid025',.25,5),('grid0125',.125,5),('grid0',0.,5),('linear',None,5),
          ('native_k8',1.,8),('native_k12',1.,12),('native_k20',1.,20),('grid05_k12',.5,12),('grid025_k12',.25,12)]
def features(h,relay,alpha,k):
    x=torch.tensor(relay).unsqueeze(0)
    if alpha==1.:
        ec=h.encode_ec(x)
    else:
        p=(x/x.square().mean(-1,keepdim=True).sqrt().clamp_min(1e-6))@h.w_in_ec.T
        ec=torch.tanh(p) if alpha is None else torch.cos(alpha*h.grid_freq*p+h.grid_phase)
    drive=ec@h.w_ec_dg.T-h.dg_thresh.unsqueeze(0)
    idx=drive.topk(k,dim=1).indices
    dg=torch.zeros_like(drive);dg.scatter_(1,idx,1.)
    # Same native sparse gather, generalized to specified fixed k for diagnosis.
    v,ii=dg.topk(k,dim=-1)
    cue=torch.relu((h.w_dg_ca3[:,ii]*v.unsqueeze(0)).sum(-1).movedim(0,-1))
    return ec,dg,cue
def run(path,driftpath):
    d=json.load(open(path))['result'];other=json.load(open(driftpath))['result'];seed=d['seed']
    h=Hippocampus(HippocampusCfg(),seed+204)
    assert all(sha(getattr(h,k))==s for k,s in other['geometry'].items())
    result={}
    for name,alpha,k in POLICIES:
        rows=[];unique=0
        for stage in (0,1):
            old=[features(h,r['old_frames'][stage]['relay']['values'],alpha,k) for r in d['rows']]
            new=[features(h,r['new_frames'][stage]['relay']['values'],alpha,k) for r in d['rows']]
            anchors=bipolar(torch.stack([x[2].flatten() for x in old]))
            unique+=len(torch.unique(anchors,dim=0))
            for i,(l,r) in enumerate(zip(old,new)):
                active_l=l[1]>0;active_r=r[1]>0
                expected=pre_score(r[2],anchors,i)
                if name=='native':assert sha(l[0])==d['rows'][i]['old_frames'][stage]['ec_sha'] and sha(l[1])==d['rows'][i]['old_frames'][stage]['dg_sha']
                rows.append(dict(owner=i,stage=stage,score=expected,ec_cos=float(torch.nn.functional.cosine_similarity(l[0],r[0],dim=-1)),
                                 dg_overlap=int((active_l&active_r).sum()),dg_jaccard=float((active_l&active_r).sum()/(active_l|active_r).sum())))
        result[name]=dict(n=len(rows),unique_old_codes=unique,unique=sum(x['score']['unique'] for x in rows),
                          target=sum(x['score']['target'] for x in rows)/len(rows),margin=sum(x['score']['margin'] for x in rows)/len(rows),
                          mean_ec_cos=sum(x['ec_cos'] for x in rows)/len(rows),mean_dg_overlap=sum(x['dg_overlap'] for x in rows)/len(rows),
                          mean_dg_jaccard=sum(x['dg_jaccard'] for x in rows)/len(rows))
    return dict(seed=seed,metrics=result)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dir',type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1)
    runs=[run(a.dir/f'factor_{s}.json',a.dir/f'drift_{s}.json') for s in (135,137)]
    result={}
    for name,_,_ in POLICIES:
        x=[r['metrics'][name] for r in runs];n=sum(v['n'] for v in x)
        result[name]=dict(n=n,unique_old_codes=sum(v['unique_old_codes'] for v in x),unique=sum(v['unique'] for v in x),
                          **{k:sum(v[k]*v['n'] for v in x)/n for k in ('target','margin','mean_ec_cos','mean_dg_overlap','mean_dg_jaccard')})
    (a.dir/'grid_sensitivity.json').write_text(json.dumps(dict(metrics=result,runs=runs),indent=2,allow_nan=False)+'\n')
    print(json.dumps(result,indent=2))
