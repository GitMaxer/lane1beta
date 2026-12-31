"""M221: cheap group-held sign decodability probe on the exact M215/M216
retrospective rich afferent. physical(r,0) means even frames of the entire
observed episode, NOT first .5s. No inference-time decoder intervention.
Probe tests whether prior native silence is upstream feature ambiguity or
downstream physical/readout collapse. A linear probe is diagnostic only.
"""
import argparse,json
from pathlib import Path
import numpy as np
from .benchmark_kit_motion_caption import rows,physical
from .benchmark_kit_signed_operators import effect

def panel(seed,rs,X,Y):
    rng=np.random.default_rng(seed);groups=list(rng.permutation(sorted({r['group'] for r in rs})));fit=set(groups[:int(.65*len(groups))]);fi=[i for i,r in enumerate(rs) if r['group'] in fit];he=[i for i,r in enumerate(rs) if r['group'] not in fit]
    fm=X[fi].mean(0);fs=np.maximum(X[fi].std(0),.05);R=rng.choice((-1.,1.),size=(256,X.shape[1]))/np.sqrt(X.shape[1]);M=(X-fm)/fs@R.T
    def select(ids,sign,n):
        z=[i for i in ids if Y[i]*sign>=np.pi/2 and np.linalg.norm(M[i])>1e-12];rng.shuffle(z);chosen=[];people=set()
        for i in z:
            if rs[i]['group'] in people:continue
            chosen.append(i);people.add(rs[i]['group'])
            if len(chosen)>=n:break
        return chosen
    train=select(fi,-1,6)+select(fi,1,6);test=select(he,-1,4)+select(he,1,4)
    if len(train)<8 or not test:return dict(seed=seed,qualified=False,train=len(train),test=len(test))
    extensive=[i for i in fi if abs(Y[i])>=np.pi/2];held=[i for i in he if abs(Y[i])>=np.pi/2]
    def normalize(z):return z/np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1e-12)
    out={}
    for mode,F in [('exact256',normalize(M)),('raw',normalize((X-fm)/fs))]:
        for pool,ids in [('native12',train),('all_fit',extensive)]:
            if len(set(np.sign(Y[ids])))<2:continue
            # Group-balanced label signal, lambda fixed independently of
            # held samples; no feature/label from HELD participates in FIT.
            G=np.array([rs[i]['group'] for i in ids]);_,rev,cnt=np.unique(G,return_inverse=True,return_counts=True)
            w=np.sqrt(1/cnt[rev]);A=np.column_stack((F,np.ones(len(F))));T=np.sign(Y[ids]);Aw=A[ids]*w[:,None]
            K=Aw@Aw.T+.1*np.eye(len(ids));W=Aw.T@np.linalg.solve(K,T*w)
            order=np.argsort(G,kind='stable');shift=int(cnt.max())
            if shift*2>len(ids):continue
            pr=np.empty(len(ids),int);pr[order]=np.roll(order,shift);assert np.all(G[pr]!=G)
            S=Aw.T@np.linalg.solve(K,T[pr]*w)
            def score(v,ix):
                p=A[ix]@v;t=np.sign(Y[ix]);return dict(n=len(ix),correct=int(np.sum(np.sign(p)==t)),negative_correct=int(np.sum((p<0)&(t<0))),positive_correct=int(np.sum((p>0)&(t>0))),negative=int(np.sum(t<0)),positive=int(np.sum(t>0)),signed_margin_mean=float(np.mean(p*t)))
            out[f'{mode}:{pool}']=dict(fit=score(W,ids),exact_native_held=score(W,test),all_held=score(W,held),mispaired_exact_held=score(S,test),mispaired_all_held=score(S,held))
    return dict(seed=seed,qualified=True,native_fit=len(train),native_held=len(test),all_fit=len(extensive),all_held=len(held),arms=out)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--limit',type=int);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    rs,manifest=rows(a.assets,a.limit);X=np.stack([physical(r,0) for r in rs]);Y=np.stack([effect(r) for r in rs])[:,2];panels=[]
    for seed in range(214101,214152,10):
        r=panel(seed,rs,X,Y);panels.append(r);print(seed,r.get('arms',{}).get('exact256:native12'),flush=True)
    a.out.write_text(json.dumps(dict(scope='retrospective full observed even-frame motion signature -> net yaw sign, exact M215 rich afferent probe; group split, no native decoder changes and no prospective claim',source='https://doi.org/10.1089/big.2016.0028',manifest=manifest,panels=panels,complete=True),indent=2,sort_keys=True)+'\n')
