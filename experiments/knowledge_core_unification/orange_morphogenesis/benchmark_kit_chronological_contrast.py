"""M238 chronological difference memory from actual explicit ordered captions.
Separate single-clause physical map and observed compound-order residual,
no annotated action boundaries. Data-only physical change split; CAL chooses
fixed midpoint vs strongest physical change, ridge and residual gain. Actor
held original clause order vs swapped and wrong actual source controls.
"""
import argparse,json
from pathlib import Path
import numpy as np
from .benchmark_kit_motion_caption import rows
from .benchmark_scope_operator import Native
from .benchmark_kit_weak_temporal_grounding import split,physical_bins
from .local_dendritic_intervention import unit

def run(seed,rs,tokens,views):
    groups=sorted({r['group'] for r in rs});rng=np.random.default_rng(seed);groups=list(rng.permutation(groups));nf=int(.6*len(groups));nc=int(.2*len(groups))
    sets=[set(groups[:nf]),set(groups[nf:nf+nc]),set(groups[nf+nc:])]
    fi,ca,he=[[i for i,r in enumerate(rs) if r['group'] in g] for g in sets]
    X=np.stack([r['bins'] for r in rs]);mu=X[fi].reshape(-1,X.shape[-1]).mean(0);sd=np.maximum(X[fi].reshape(-1,X.shape[-1]).std(0),.05);Y=(X-mu)/sd
    caps={i:[s for q in r['captions'] if (s:=split(q)) is not None] for i,r in enumerate(rs)}
    def cases(ix,n):return [(i,s) for i in ix for s in caps[i] if len(s)==n]
    singles=cases(fi,1);comp=cases(fi,2);cal=cases(ca,2);held=cases(he,2)
    if min(len(singles),len(comp))<4 or len(cal)<2 or len(held)<2:return dict(seed=seed,qualified=False,counts=[len(singles),len(comp),len(cal),len(held)])
    doc=[q for i,s in singles+comp for q in s];vocab=sorted({t for q in doc for t in tokens[q]});vi={v:i for i,v in enumerate(vocab)};df=np.zeros(len(vi))
    for q in doc:
        for t in set(tokens[q]):df[vi[t]]+=1
    idf=np.log((len(doc)+1)/(df+1))+1;R=rng.choice((-1.,1.),size=(len(vi),512))/np.sqrt(512.)
    def feat(q,mode):
        if mode=='native64':return views[q]
        z=np.zeros(len(vi))
        for t in tokens[q]:
            if t in vi:z[vi[t]]+=1
        z*=idf
        if mode=='hdc512':z=z@R
        return unit(z) if np.linalg.norm(z)>1e-12 else z
    # Boundary candidate chosen from *physical data alone*, without
    # optimizing language match on held source.
    midpoint=Y[:,:3].mean(1)-Y[:,3:].mean(1)
    changes=np.sum(np.diff(Y,axis=1)**2,axis=2)
    # Avoid extreme one-bin fragments, choose strongest among2,3,4.
    cuts=np.argmax(changes[:,1:4],axis=1)+2
    physical=np.stack([y[:k].mean(0)-y[k:].mean(0) for y,k in zip(Y,cuts)])
    targets={'midpoint':midpoint,'physical_change':physical}
    def weights(rows):
        cnt={i:sum(j==i for j,_ in rows) for i,s in rows};gc={g:sum(rs[i]['group']==g for i in cnt) for g in {rs[i]['group'] for i in cnt}}
        return np.sqrt([1/(cnt[i]*gc[rs[i]['group']]) for i,s in rows])
    ws=weights(singles);wc=weights(comp)
    # Same actual FIT source multiplicity, matched bijective wrong physical
    # clips across actor groups. Only source association changes.
    order=sorted(fi,key=lambda i:rs[i]['group']);shift=max(sum(rs[j]['group']==rs[i]['group'] for j in fi) for i in fi)
    if shift*2>len(fi):return dict(seed=seed,qualified=False)
    wrong=dict(zip(order,np.roll(order,shift)));assert all(rs[i]['group']!=rs[j]['group'] for i,j in wrong.items())
    wrongh={i:next(j for j in he if rs[i]['group']!=rs[j]['group']) for i in he}
    def ridge(A,T,w,l):
        aw=A*w[:,None];return aw.T@np.linalg.solve(aw@aw.T+l*np.eye(len(A)),T*w[:,None])
    def metrics(pairs,W,mode,target,mis=False):
        a=[]
        for i,s in pairs:
            d=(feat(s[0],mode)-feat(s[1],mode))@W;t=target[wrongh[i] if mis else i]
            a.append(float(d@t/(max(np.linalg.norm(d)*np.linalg.norm(t),1e-12))))
        z=np.asarray(a);return dict(n=len(z),correct=int((z>1e-8).sum()),wrong=int((z<-1e-8).sum()),ties=int((abs(z)<=1e-8).sum()),margin=float(z.mean()),margins=a)
    out={}
    for mode in ('native64','tfidf','hdc512'):
        A=np.stack([feat(s[0],mode) for i,s in singles]);C=np.stack([feat(s[0],mode)-feat(s[1],mode) for i,s in comp])
        opts=[]
        for l in (.01,.1,1.):
            W0=ridge(A,np.stack([Y[i].mean(0) for i,s in singles]),ws,l)
            S0=ridge(A,np.stack([Y[wrong[i]].mean(0) for i,s in singles]),ws,l)
            for name,target in targets.items():
                for lc in (.01,.1,1.):
                    residual=np.stack([target[i] for i,s in comp])-C@W0
                    wrong_res=np.stack([target[wrong[i]] for i,s in comp])-C@S0
                    dW=ridge(C,residual,wc,lc);dS=ridge(C,wrong_res,wc,lc)
                    for gain in (0.,.25,.5,1.):
                        W=W0+gain*dW;S=S0+gain*dS;m=metrics(cal,W,mode,target)
                        opts.append((m['correct']-m['wrong'],m['margin'],l,lc,gain,name,W,S,W0))
        _,_,l,lc,gain,name,W,S,W0=max(opts,key=lambda x:(x[0],x[1],-x[4]))
        target=targets[name];real=metrics(held,W,mode,target);rev=metrics(held,W,mode,-target)
        assert np.max(abs(np.asarray(real['margins'])+np.asarray(rev['margins'])))<1e-12
        out[mode]=dict(lambda_single=l,lambda_contrast=lc,gain=gain,boundary=name,cal=metrics(cal,W,mode,target),held=real,baseline_held=metrics(held,W0,mode,target),mispaired_fit=metrics(held,S,mode,target),wrong_held_clip=metrics(held,W,mode,target,mis=True))
    selected=max(out,key=lambda a:(out[a]['cal']['correct']-out[a]['cal']['wrong'],out[a]['cal']['margin']))
    return dict(seed=seed,qualified=True,counts=[len(singles),len(comp),len(cal),len(held)],selected=selected,arms=out)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--limit',type=int);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    rs,manifest=rows(a.assets,a.limit);rs=[dict(r,bins=z) for r in rs if (z:=physical_bins(r)) is not None]
    native=Native(a.assets,237101);phrases=sorted({w for r in rs for q in r['captions'] if (s:=split(q)) is not None for w in s})
    tokens={q:tuple(native.ids(q)) for q in phrases};views={q:unit(np.asarray(native.views(tokens[q])).sum(0)) for q in phrases};assert native.pins()==native.initial
    panels=[]
    for seed in range(237101,237152,10):
        r=run(seed,rs,tokens,views);panels.append(r);print(seed,r.get('counts'),r.get('selected'),{k:(z['held']['correct'],z['baseline_held']['correct'],z['mispaired_fit']['correct'],z['wrong_held_clip']['correct'],z['gain']) for k,z in r.get('arms',{}).items()},flush=True)
    a.out.write_text(json.dumps(dict(scope='explicit ordered natural KIT clauses, physical change contrast from observed effect distribution; real actor group-held source control; no individual frame labels or native output',source='https://doi.org/10.1089/big.2016.0028',research='https://arxiv.org/abs/2407.15408',manifest=manifest,qualified_clips=len(rs),phrases=len(phrases),panels=panels,complete=True),indent=2,sort_keys=True)+'\n')
