"""M73 factored content/key roles and same-source formulation consistency from paired
author-supplied language. No action category target, only physical vectors.
Participants and formulation templates split; inverse audit external only.
"""
from pathlib import Path
import argparse,json
import numpy as np
from .benchmark_hapt_effects import load,HAPT_SHA,PHRASES,vector
from .benchmark_scope_operator import Native,ASSETS,NAMES
from .benchmark_bpe_geometry_acquisition import feature
from .local_dendritic_intervention import unit
from .directed_role_geometry import fit_role,predict_role
from .factored_role_consistency import fit_factored

# Only the authored observed linguistic stimulus has endpoint names.
# Learner sees BPE IDs and measured before/after vectors, no parsed names.
STATES={7:('standing','sitting'),8:('sitting','standing'),9:('sitting','lying'),10:('lying','sitting'),11:('standing','lying'),12:('lying','standing')}
FIT=('from {a} to {b}','to {b} from {a}','begin {a} then finish {b}','finish {b} after being {a}')
CAL=('start {a} and end {b}','end {b} following {a}')
HELD=('move from {a} into {b}','reach {b} having started {a}','initially {a} ultimately {b}','ultimately {b} initially {a}')
SYN={'standing':'upright','sitting':'seated','lying':'horizontal'}
def metrics(p,y):
    p=np.asarray(p);y=np.asarray(y);delta=p[:,1]-p[:,0];truth=y[:,1]-y[:,0]
    mse=float(np.mean((p-y)**2));d=float(np.mean((delta-truth)**2));cos=np.sum(delta*truth,1)/np.maximum(np.linalg.norm(delta,axis=1)*np.linalg.norm(truth,axis=1),1e-12)
    own=np.mean((p-y)**2,(1,2));swapped=np.mean((p.flip(1)-y)**2,(1,2)) if hasattr(p,'flip') else np.mean((p[:,::-1]-y)**2,(1,2))
    return dict(count=len(y),state_mse=mse,directed_mse=d,mean_cosine=float(cos.mean()),positive_direction=int(sum(cos>0)),correct_vs_swapped=int(sum(own<swapped)))
def run(seed,events,users,n):
    rng=np.random.default_rng(seed);u=list(rng.permutation(users));parts={'fit':u[:12],'cal':u[12:19],'held':u[19:]};names=[x for x in dict.fromkeys(NAMES.split()) if len(n.ids(x))==1];names=list(rng.permutation(names));pools={p:names[i*20:(i+1)*20] for i,p in enumerate(parts)}
    data={p:[] for p in ('fit','cal','held','synonym','seen')};pairs={}
    for part,ss in parts.items():
        templates={'fit':FIT,'cal':CAL,'held':HELD}[part]
        for j,s in enumerate(ss):
            for a,(before,after) in STATES.items():
                ev=events[s,a];b=ev['before'];q=ev['after'];y=np.stack((vector(b,b,256,'boundary_state'),vector(q,b,256,'boundary_state')))
                def make(t,aa=before,bb=after):name=rng.choice(pools[part]);return (tuple(n.ids(name+' '+t.format(a=aa,b=bb))),y,int(s),a)
                # Repeated paraphrases of one observation aren't independent
                # physical sources; no participant overlap across roles.
                for t in templates:data[part].append(make(t))
                if part=='held':
                    for t in HELD:data['synonym'].append(make(t,SYN[before],SYN[after]))
                    for t in FIT:data['seen'].append(make(t))
    x=[r[0] for r in data['fit']];y=np.stack([r[1] for r in data['fit']]);cx=[r[0] for r in data['cal']];cy=np.stack([r[1] for r in data['cal']])
    outcomes={}
    for mode in ('ordered','factored','factored_consistency'):
        model,vocab,epoch,h=fit_role(x,y,cx,cy,seed,'ordered') if mode=='ordered' else fit_factored(x,y,cx,cy,[(r[2],r[3]) for r in data['fit']],seed,consistency=.15 if mode=='factored_consistency' else 0.);outcomes[mode]=dict(epoch=epoch,cal_history=h,metrics={})
        for part in ('held','synonym','seen'):
            p,z,a=predict_role(model,vocab,[r[0] for r in data[part]]);truth=np.stack([r[1] for r in data[part]])
            outcomes[mode]['metrics'][part]=metrics(p,truth)
    # linear baseline. No output-logit manipulation.
    def native(seq):return np.stack([unit(feature(n.views(q),'position_map')) for q in seq])
    tx=native(x);tc=native(cx);mu=tx.mean(0);ym=y.reshape(len(y),-1).mean(0);target=y.reshape(len(y),-1)-ym;opts=[]
    for l in (.01,.1,1.):
        w=np.linalg.solve((tx-mu).T@(tx-mu)+l*np.eye(64),(tx-mu).T@target);pred=((tc-mu)@w+ym).reshape(-1,2,256);opts.append((metrics(pred,cy)['directed_mse'],l,w))
    _,l,w=min(opts,key=lambda z:z[0]);outcomes['native_linear']=dict(ridge=l,metrics={})
    for part in ('held','synonym','seen'):
        pred=((native([r[0] for r in data[part]])-mu)@w+ym).reshape(-1,2,256);outcomes['native_linear']['metrics'][part]=metrics(pred,np.stack([r[1] for r in data[part]]))
    assert n.initial==n.pins();return dict(seed=seed,participants={p:len(ss) for p,ss in parts.items()},unique_physical_fit=len(parts['fit'])*6,unique_physical_cal=len(parts['cal'])*6,unique_physical_held=len(parts['held'])*6,rows={k:len(v) for k,v in data.items()},outcomes=outcomes)
if __name__=='__main__':
    c=argparse.ArgumentParser();c.add_argument('--assets',type=Path,required=True);c.add_argument('--out',type=Path,required=True);a=c.parse_args();events,users=load(a.assets/'hapt'/'hapt.zip');rows=[]
    for seed in (72101,72111,72121):
        n=Native(a.assets,seed);r=run(seed,events,users,n);rows.append(r);print(r,flush=True)
    a.out.write_text(json.dumps(dict(scope='factored input role values and ordered context keys, repeated formulation same-source consistency, actual paired measured HAPT, detached probe',source='https://doi.org/10.24432/C54G7M',archive_sha=HAPT_SHA,panels=rows),indent=2,sort_keys=True)+'\n')
