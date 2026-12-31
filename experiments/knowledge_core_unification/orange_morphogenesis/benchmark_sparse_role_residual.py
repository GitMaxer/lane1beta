"""M419 actual BPE local observed operator versus identity/population/shuffle."""
from __future__ import annotations
import argparse,json,math
from dataclasses import asdict
from pathlib import Path
import numpy as np
import torch
from ziwago.core.sdr import CompositionalVSABPEEncoder
from .benchmark_hmt2_held_morphology import candidate_pairs,allocation,SHA,verify,VOCAB_SHA,MERGES_SHA,pin
from .sparse_role_residual import fit_model,qualify,candidate,assess,predict

def disjoint(panels):
    # Full before/after address uniqueness across source split, then repeat
    # at module resolution. Held identity reserved before FIT; no ranking
    # or observed success used to reserve the split.
    used=set();result={}
    for name in ('held','gateB','gateA','protected','fit'):
        x,y=panels[name];k=[]
        for i,(a,b) in enumerate(zip(x,y)):
            u,v=a.tobytes(),b.tobytes()
            if u==v or u in used or v in used:continue
            used.update((u,v));k.append(i)
        result[name]=(x[k],y[k])
    return result

def run(seed,assets):
    rng=np.random.default_rng(seed);v=assets/'data/gpt2/vocab.json';m=assets/'data/gpt2/merges.txt';verify(v,VOCAB_SHA);verify(m,MERGES_SHA)
    enc=CompositionalVSABPEEncoder(str(v),str(m),seed=seed);rows={s:candidate_pairs(assets/f'ud-ewt/en_ewt-ud-{s}.conllu',enc,s)for s in SHA};groups,ids=allocation(rows,seed)
    groups['gateA']={k:v[:len(v)//2]for k,v in groups['cal'].items()};groups['gateB']={k:v[len(v)//2:]for k,v in groups.pop('cal').items()}
    ids=sorted(ids);lookup={x:i for i,x in enumerate(ids)};before=(pin(enc.w_proj),pin(enc.base_active_bins),pin(enc.hashed_sdr.micro_weights),enc.hashed_sdr.learn_updates,pin(torch.random.get_rng_state()))
    B=enc.compile_harmonic_microzones(ids).bins;assert before==(pin(enc.w_proj),pin(enc.base_active_bins),pin(enc.hashed_sdr.micro_weights),enc.hashed_sdr.learn_updates,pin(torch.random.get_rng_state()))
    roles=sorted(set.intersection(*(set(g)for g in groups.values())));out=[]
    for role in roles:
        panel={n:(B[[lookup[x]for _,_,x,y in g[role]]],B[[lookup[y]for _,_,x,y in g[role]]])for n,g in groups.items()}
        panel=disjoint(panel)
        for m in range(8):
            X=disjoint({n:(x[:,m,:],y[:,m,:])for n,(x,y)in panel.items()});counts={n:len(x)for n,(x,y)in X.items()}
            if counts['fit']<24 or min(counts['gateA'],counts['gateB'],counts['held'],counts['protected'])<8:
                out.append(dict(role=role,module=m,status='insufficient',counts=counts));continue
            x,y=X['fit'];models=dict(conditional=fit_model(x,y),population=fit_model(x,y,population_only=True),shuffled=fit_model(x,y[rng.permutation(len(y))]));result={}
            for k,model in models.items():
                policy=qualify(model,X['gateA'],X['gateB']);p=asdict(policy);p['threshold']=policy.threshold if math.isfinite(policy.threshold)else None
                score={}
                for name,(u,vv)in X.items():
                    pred,adv=candidate(model,u);score[name]=dict(raw=assess(u,vv,pred,adv,0.),admitted=assess(u,vv,pred,adv,policy.threshold if policy.reason=='qualified'else np.inf))
                # Independent earlier protected addresses can only veto further;
                # retain exact identity when the candidate would lose one.
                if policy.reason=='qualified' and score['protected']['admitted']['loss']:
                    p['reason']='protected_rejected'
                    for n,(u,vv)in X.items():
                        pred,adv=candidate(model,u);score[n]['admitted']=assess(u,vv,pred,adv,np.inf)
                result[k]=dict(policy=p,scores=score,logical_model_bytes=model.prior.nbytes+model.conditional_delta.nbytes)
            out.append(dict(role=role,module=m,status='evaluated',counts=counts,results=result))
    return dict(seed=seed,captured=len(B),panels=out,source_state_unchanged=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);args=p.parse_args();torch.set_num_threads(1);out=[]
    for seed in range(419101,419221,10):
        r=run(seed,args.assets);out.append(r);print(seed,sum(x['status']=='evaluated'for x in r['panels']),[(x['role'],x['module'],x['results']['conditional']['policy']['reason'],x['results']['conditional']['scores']['held']['admitted'])for x in r['panels']if x['status']=='evaluated'and x['results']['conditional']['policy']['reason']=='qualified'],flush=True)
        args.out.write_text(json.dumps(dict(complete=len(out)==12,scope='actual BPE same corpus separate source partitions, role supplied, exact full/local address disjoint, one substitution, no native ticks',panels=out),indent=2,sort_keys=True,allow_nan=False)+'\n')
