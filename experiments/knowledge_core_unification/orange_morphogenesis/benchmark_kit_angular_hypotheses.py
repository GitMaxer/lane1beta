"""M219: source-group-balanced multidimensional conditional effect memory.
Each source actor contributes at most one nearest observed transition,
preventing repeated windows from inflating evidence. Distributions over
measured signed physical effects preserve competing hypotheses; not facts
or proof of autonomous semantics. FIT/CAL/HELD actors are separate.
"""
import argparse,json
from pathlib import Path
import numpy as np
from .benchmark_kit_motion_caption import rows
from .benchmark_kit_online_angular_memory import windows

def normalized(z):
    return z/np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1e-12)

def source_neighbors(query,fit,groups):
    """Return one best observed episode per source group, stable tie order."""
    sims=query@fit.T;idx=[];scores=[]
    for g in sorted(set(groups)):
        ix=np.flatnonzero(groups==g);win=np.argmax(sims[:,ix],axis=1);idx.append(ix[win]);scores.append(sims[np.arange(len(query)),ix[win]])
    return np.stack(idx,axis=1),np.stack(scores,axis=1)

def distribution(idx,sim,targets,k,temp):
    order=np.argsort(-sim,axis=1,kind='stable')[:,:k]
    z=np.take_along_axis(sim,order,axis=1);t=targets[np.take_along_axis(idx,order,axis=1)]
    w=np.exp((z-z[:,:1])/temp);w/=w.sum(1,keepdims=True)
    label=np.where(abs(t)>=.2,np.sign(t),0).astype(int)+1
    probs=np.stack([(w*(label==j)).sum(1) for j in range(3)],axis=1)
    return probs,(w*t).sum(1),z[:,0],np.sum(1/(w*w).sum(1)>1.99) # effective support count audit

def run(seed,X,Y,B,G,C):
    rng=np.random.default_rng(seed);groups=list(rng.permutation(np.unique(G)));n=len(groups)
    sets=[set(z) for z in (groups[:int(.6*n)],groups[int(.6*n):int(.8*n)],groups[int(.8*n):])]
    fi,ca,he=[np.flatnonzero(np.isin(G,list(s))) for s in sets]
    def weights(ix):
        _,rev,count=np.unique(G[ix],return_inverse=True,return_counts=True);return 1/count[rev]
    def mean(z,ix):return float(np.average(z,weights=weights(ix)))
    truth=np.where(abs(Y)>=.2,np.sign(Y),0).astype(int)+1;oh=np.eye(3)[truth]
    w=weights(fi);mu=np.average(X[fi],axis=0,weights=w);sd=np.maximum(np.sqrt(np.average((X[fi]-mu)**2,axis=0,weights=w)),.05);A=(X-mu)/sd
    # Matched bijective cross-actor source misassociation.
    order=np.argsort(G[fi],kind='stable');shift=int(max(np.unique(G[fi],return_counts=True)[1]));assert shift*2<=len(fi)
    sh=np.empty(len(fi),dtype=int);sh[order]=fi[np.roll(order,shift)];assert np.all(G[sh]!=G[fi])
    def brier(probs,ix):return mean(np.sum((probs-oh[ix])**2,axis=1),ix)
    prior=np.average(oh[fi],axis=0,weights=w);priorC=np.tile(prior,(len(ca),1));priorH=np.tile(prior,(len(he),1))
    candidates={}
    for mode,F in [('yaw2',B),('raw_joint',A)]+[(f'hdc{d}',np.tanh(A@rng.choice((-1.,1.),size=(X.shape[1],d))/np.sqrt(X.shape[1]))) for d in (64,256,512)]:
        # Positive bias coordinate prevents zero yaw direction ambiguity
        # while leaving unit geometry and same source support protocol.
        Z=normalized(np.column_stack((F,np.ones(len(F)))))
        ci,cs=source_neighbors(Z[ca],Z[fi],G[fi]);hi,hs=source_neighbors(Z[he],Z[fi],G[fi])
        options=[]
        for k in (3,6,12,24):
            for temp in (.025,.1,.4):
                p,y,s,e=distribution(ci,cs,Y[fi],k,temp)
                options.append((brier(p,ca),k,temp,p,y,s,int(e)))
        cost,k,temp,p,y,s,e=min(options,key=lambda z:(z[0],z[1],z[2]))
        q,v,h,eh=distribution(hi,hs,Y[fi],k,temp);m,mv,_,_=distribution(hi,hs,Y[sh],k,temp)
        candidates[mode]=(cost,k,temp,p,y,s,q,v,h,m,mv,e,int(eh))
    def score(p,v,ix):
        pred=np.argmax(p,axis=1);a=pred!=1;correct=a&(pred==truth[ix])
        return dict(n=len(ix),brier=brier(p,ix),mse=mean((Y[ix]-v)**2,ix),correct=int(correct.sum()),wrong=int((a&~correct).sum()),neutral_false=int((a&(truth[ix]==1)).sum()),admitted=int(a.sum()))
    out={}
    for mode,(cost,k,temp,p,y,s,q,v,h,m,mv,e,eh) in candidates.items():
        # Require group-weighted high CAL precision, with both sign classes
        # chosen separately and >=3 distinct held-out calibration groups
        # per admitted sign. No output selection or proof of certainty.
        gates={}
        for sign in (0,2):
            opts=[]
            for cut in (.5,.6,.7,.8,.9,.95):
                for simcut in (-1.,float(np.quantile(s,.25)),float(np.quantile(s,.5)),float(np.quantile(s,.75))):
                    keep=(np.argmax(p,axis=1)==sign)&(p[:,sign]>=cut)&(s>=simcut)
                    if len(set(G[ca][keep]))<3:continue
                    ww=weights(ca);prec=float(np.sum(ww*keep*(truth[ca]==sign))/np.sum(ww*keep))
                    if prec>=.9:opts.append((float(np.sum(ww*keep)),cut,simcut,prec))
            gates[sign]=max(opts,key=lambda x:(x[0],x[3],x[1]))[1:] if opts else None
        def strict(probs,sim,ix):
            keep=np.zeros(len(ix),bool);pred=np.argmax(probs,axis=1)
            for sign,g in gates.items():
                if g is not None:keep|=(pred==sign)&(probs[:,sign]>=g[0])&(sim>=g[1])
            correct=keep&(pred==truth[ix])
            return dict(admitted=int(keep.sum()),correct=int(correct.sum()),wrong=int((keep&~correct).sum()),groups=len(set(G[ix][keep])),neutral_false=int((keep&(truth[ix]==1)).sum()))
        out[mode]=dict(cal_brier=cost,k=k,temp=temp,cal_support_ge2=e,held_support_ge2=eh,held=score(q,v,he),mispaired=score(m,mv,he),gates=gates,strict_cal=strict(p,s,ca),strict_held=strict(q,h,he))
    chosen=min(out,key=lambda a:out[a]['cal_brier'])
    return dict(seed=seed,groups=[len(s) for s in sets],selected=chosen,prior_cal=brier(priorC,ca),prior_held=brier(priorH,he),arms=out)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--limit',type=int);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    rs,manifest=rows(a.assets,a.limit);X,Y,B,G,C=windows(rs);panels=[]
    for seed in range(217101,217152,10):
        r=run(seed,X,Y,B,G,C);panels.append(r);print(seed,r['selected'],r['arms'][r['selected']]['held'],r['arms'][r['selected']]['strict_held'],flush=True)
    a.out.write_text(json.dumps(dict(scope='group balanced source conditional distributions of real prospective angular effects; each FIT actor one vote, independent CAL selection and gate, exact same observed windows as M217',source='https://doi.org/10.1089/big.2016.0028',manifest=manifest,total_windows=len(X),panels=panels,complete=True),indent=2,sort_keys=True)+'\n')
