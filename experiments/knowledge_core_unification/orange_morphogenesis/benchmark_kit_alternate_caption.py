"""M189 one observed real caption/motion source, alternative human
descriptions held from the same clip. Source-subject FIT/CAL/HELD groups
disjoint; identity retrieval diagnostic, not synonym truth or actor intent.
"""
import argparse,json
from pathlib import Path
import numpy as np
from .benchmark_kit_motion_caption import rows,physical,encode
from .benchmark_scope_operator import Native
from .local_dendritic_intervention import unit
from .numeric_leaf_support import threshold,qualify

def run(seed,rs,cache):
    groups=sorted({r['group'] for r in rs});rng=np.random.default_rng(seed);groups=list(rng.permutation(groups));nf=max(1,int(.5*len(groups)));nc=max(1,int(.25*len(groups)))
    sets=[set(groups[:nf]),set(groups[nf:nf+nc]),set(groups[nf+nc:])]
    split={k:[i for i,r in enumerate(rs) if r['group'] in g] for k,g in zip(('fit','cal','held'),sets)}
    fi,ca,he=(split[k] for k in ('fit','cal','held'))
    caps={i:[q for q in r['captions'] if q in cache] for i,r in enumerate(rs)}
    # Need genuine distinct recorded alternate descriptions.
    galleries={k:[i for i in v if len(caps[i])>=2] for k,v in [('cal',ca),('held',he)]}
    if min(map(len,galleries.values()))<3:return dict(seed=seed,qualified=False,counts={k:len(v) for k,v in galleries.items()})
    train=[(i,q) for i in fi for q in caps[i]]
    if len(train)<8:return dict(seed=seed,qualified=False)
    x=np.stack([physical(r,0) for r in rs]);y=np.stack([physical(r,1) for r in rs]);mu=x[fi].mean(0);sd=np.maximum(x[fi].std(0),.05);_,_,vt=np.linalg.svd((x[fi]-mu)/sd,full_matrices=False);basis=vt[:min(32,len(fi)-1)]
    z=(x-mu)/sd@basis.T;w=(y-mu)/sd@basis.T
    # Text features fit vocabulary and IDF on independent FIT plus only
    # observed first caption of current gallery; never alternate captions.
    vocab=sorted({t for i,q in train for t in cache[q]['bpe']}|{t for k in galleries for i in galleries[k] for t in cache[caps[i][0]]['bpe']})
    vi={t:i for i,t in enumerate(vocab)};df=np.zeros(len(vocab))
    for _,q in train:
        for t in set(cache[q]['bpe']):df[vi[t]]+=1
    idf=np.log((len(train)+1)/(df+1))+1;H=np.stack([np.random.default_rng(seed+104729*int(t)).choice((-1.,1.),size=512) for t in vocab])
    def vec(q,mode):
        if mode not in ('bpe_tfidf','bpe_hash512'):return np.asarray(cache[q][mode])
        v=np.zeros(len(vi))
        for t in cache[q]['bpe']:
            if t in vi:v[vi[t]]+=1
        v=v*idf
        if mode=='bpe_hash512':v=v@H
        return unit(v) if np.linalg.norm(v)>0 else v
    def normal(x):return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)
    out={}
    for mode in ('native64','native_position64','hdc512','bpe_hash512','bpe_tfidf'):
        A=np.stack([vec(q,mode) for i,q in train]);Y=z[[i for i,q in train]];counts={i:len(caps[i]) for i in fi};wt=np.sqrt([1/counts[i] for i,q in train]);Aw=A*wt[:,None];Yw=Y*wt[:,None]
        # Independent FIT map, regularization chosen on CAL held motion
        # alternate-caption retrieval; no held captions in train or CAL.
        modes=[(l,mix) for l in (.1,1.,10.) for mix in (0.,.25,.5,.75,1.)]
        mats={}
        for l in (.1,1.,10.):mats[l]=Aw.T@np.linalg.solve(Aw@Aw.T+l*np.eye(len(Aw)),Yw)
        def scores(part,q,l,mix):
            ix=galleries[part];v=vec(q,mode)
            gal=np.stack([vec(caps[i][0],mode) for i in ix]);lex=gal@v
            pred=v@mats[l];phy=normal(z[ix])@unit(pred) if np.linalg.norm(pred)>1e-12 else np.zeros(len(ix))
            return (1-mix)*lex+mix*phy
        def queries(part):
            ix=galleries[part];source=split[part];items=[]
            for i in ix:
                items.extend((i,q,'alternate') for q in caps[i][1:])
                items.append((i,caps[i][0],'exact'))
            # Motion exists but was not added to current gallery, not false
            # language. Candidate acceptance is exact-source ID mismatch.
            for i in source:
                if i not in ix:items.extend((None,q,'out_of_gallery') for q in caps[i])
            return items
        def ranked(part,q,l,mix):
            v=scores(part,q,l,mix);r=np.argsort(-v);ix=galleries[part]
            return ix[r[0]],float(v[r[0]]-v[r[1]]),float(v[r[0]]),[ix[i] for i in r.tolist()]
        cq=queries('cal');hq=queries('held')
        # Select by alternate retrieval only; tie-break by lower mixing.
        best=max(modes,key=lambda lm:(sum(ranked('cal',q,*lm)[0]==i for i,q,k in cq if k=='alternate'),-lm[1],-lm[0]))
        vals=[]
        for i,q,k in cq:
            if k=='exact':continue
            p,m,s,_=ranked('cal',q,*best);vals.append((m,s,int(p==i)))
        gate=threshold(vals)
        per={}
        for i,q,k in hq:
            a,m,s,rank=ranked('held',q,*best);z0=per.setdefault(k,dict(n=0,top1=0,top3=0,strict_correct=0,strict_wrong=0,refused=0))
            z0['n']+=1;z0['top1']+=int(a==i);z0['top3']+=int(i in rank[:3]);allowed=gate is not None and qualify(gate,m,s)
            if not allowed:z0['refused']+=1
            elif a==i:z0['strict_correct']+=1
            else:z0['strict_wrong']+=1
        out[mode]=dict(lambda_cal=best[0],mix_cal=best[1],gate=gate,held=per,cal_alternate_top1=sum(ranked('cal',q,*best)[0]==i for i,q,k in cq if k=='alternate'))
    return dict(seed=seed,qualified=True,counts={k:len(v) for k,v in split.items()},gallery_counts={k:len(v) for k,v in galleries.items()},models=out)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--limit',type=int);a=p.parse_args()
    rs,manifest=rows(a.assets,a.limit);native=Native(a.assets,186101);cache=encode(native,rs,186101);panels=[]
    for seed in (189101,189111,189121,189131,189141,189151):
        v=run(seed,rs,cache);panels.append(v);print(seed,v.get('gallery_counts'),{m:z['held'].get('alternate') for m,z in v.get('models',{}).items()},flush=True)
    a.out.write_text(json.dumps(dict(scope='actual alternative human captions held from same observed motion clip; FIT/CAL/HELD subject groups disjoint, only first observed caption used in gallery; diagnostic exact-source identity',source='https://doi.org/10.1089/big.2016.0028',manifest=manifest,clips=len(rs),caption_count=len(cache),panels=panels,complete=True),indent=2,sort_keys=True)+'\n')
