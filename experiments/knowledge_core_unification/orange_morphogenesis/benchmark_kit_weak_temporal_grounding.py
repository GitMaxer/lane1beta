"""M237 weak motion-language temporal grounding from human KIT captions.
Use only explicit ordered connectors (then / followed by / after that);
no annotated frame/phrase alignment. Fit single-clause clip supervision
plus soft monotone alignment for actual compound FIT descriptions.
HELD actor chronological original vs clause-reversed retrieval, matched
source misassociation and physically wrong clip. Retrospective not speech
or semantic fact acquisition.
"""
import argparse,json,re
from pathlib import Path
import numpy as np
from .benchmark_kit_motion_caption import rows
from .benchmark_scope_operator import Native
from .benchmark_kit_multichannel_effect_field import vector
from .local_dendritic_intervention import unit

ORDER=re.compile(r'\b(?:and then|then|after that|followed by)\b')
def split(text):
    p=[q.strip(' ,.;') for q in ORDER.split(text)]
    if len(p)==2 and all(len(q.split())>=3 for q in p):return p
    if len(p)==1 and not re.search(r'\b(?:and|before|after|next|subsequently|afterwards)\b',text) and len(p[0].split())>=3:return p
    return None

def physical_bins(r):
    a=r['angles'];out=[]
    for ix in np.array_split(np.arange(len(a)),6):
        if len(ix)<8:return None
        v=vector(r,ix,horizon=1.);pose=a[ix]
        out.append(np.r_[v,abs(v),np.sin(pose).mean(0),np.cos(pose).mean(0)])
    return np.stack(out)

def run(seed,rs,tokens,views):
    groups=sorted({r['group'] for r in rs});rng=np.random.default_rng(seed);groups=list(rng.permutation(groups));nf=int(.6*len(groups));nc=int(.2*len(groups))
    sets=[set(groups[:nf]),set(groups[nf:nf+nc]),set(groups[nf+nc:])]
    fi,ca,he=[[i for i,r in enumerate(rs) if r['group'] in g] for g in sets]
    X=np.stack([r['bins'] for r in rs]);mu=X[fi].reshape(-1,X.shape[-1]).mean(0);sd=np.maximum(X[fi].reshape(-1,X.shape[-1]).std(0),.05);Y=(X-mu)/sd
    caps={i:[s for q in r['captions'] if (s:=split(q)) is not None] for i,r in enumerate(rs)}
    def cases(ix,compound=False):return [(i,s) for i in ix for s in caps[i] if not compound or len(s)==2]
    A=cases(fi);B=cases(ca,True);H=cases(he,True)
    if len(A)<10 or len(B)<2 or len(H)<2:return dict(seed=seed,qualified=False,counts=[len(A),len(B),len(H)])
    # Actor-separated FIT vocabulary and IDF, repeated captions of a clip
    # are not independent physical sources.
    words=sorted({t for i,s in A for q in s for t in tokens[q]});vi={v:i for i,v in enumerate(words)};df=np.zeros(len(vi))
    docs=[q for i,s in A for q in s]
    for q in docs:
        for t in set(tokens[q]):df[vi[t]]+=1
    idf=np.log((len(docs)+1)/(df+1))+1
    rand=rng.choice((-1.,1.),size=(len(vi),512))/np.sqrt(512.)
    def feat(q,mode):
        if mode=='native64':return views[q]
        z=np.zeros(len(vi))
        for t in tokens[q]:
            if t in vi:z[vi[t]]+=1
        z*=idf
        if mode=='hdc512':z=z@rand
        return unit(z) if np.linalg.norm(z)>1e-12 else z
    segs=np.stack([np.stack([np.stack((y[:j].mean(0),y[j:].mean(0))) for j in range(1,6)]) for y in Y])
    # Matched bijective cross-actor wrong physical clip pair for training.
    order=sorted(fi,key=lambda i:rs[i]['group']);shift=max(sum(rs[j]['group']==rs[i]['group'] for j in fi) for i in fi)
    if 2*shift>len(fi):return dict(seed=seed,qualified=False,reason='dominant FIT group')
    wrong=dict(zip(order,np.roll(order,shift)));assert all(rs[i]['group']!=rs[j]['group'] for i,j in wrong.items())
    # Held wrong-clip control from different observed actor, no target label.
    wrong_h={i:next(j for j in he if rs[j]['group']!=rs[i]['group']) for i in he}
    cs={i:max(1,len(caps[i])) for i in fi};gs={g:sum(rs[i]['group']==g for i in fi) for g in sets[0]}
    roww=np.sqrt([1/(cs[i]*gs[rs[i]['group']]*len(s)) for i,s in A for q in s])
    def metrics(pairs,W,mode,reversed_motion=False,mispaired=False):
        vals=[];seen=set();marg=[]
        for i,s in pairs:
            if len(s)!=2:continue
            pp=np.stack([feat(q,mode) for q in s])@W; j=wrong_h[i] if mispaired else i
            z=segs[j]
            if reversed_motion:z=z[::-1,::-1]
            f=np.mean((z-pp[None])**2,axis=(1,2));rev=np.mean((z-pp[::-1][None])**2,axis=(1,2))
            delta=float(rev.min()-f.min());vals.append(delta);marg.append(delta)
        vv=np.asarray(vals)
        return dict(n=len(vv),correct=int(np.sum(vv>1e-8)),wrong=int(np.sum(vv<-1e-8)),ties=int(np.sum(abs(vv)<=1e-8)),mean_margin=float(vv.mean()),margins=vals)
    out={}
    for mode in ('native64','tfidf','hdc512'):
        Xf=np.stack([feat(q,mode) for i,s in A for q in s]);Aw=Xf*roww[:,None]
        def fit(l,temp,it,mis=False):
            inv=Aw.T@np.linalg.solve(Aw@Aw.T+l*np.eye(len(Aw)),np.eye(len(Aw)))
            target=[]
            for i,s in A:
                j=wrong[i] if mis else i
                target.extend([Y[j].mean(0)] if len(s)==1 else segs[j].mean(0))
            target=np.stack(target);W=inv@(target*roww[:,None])
            for _ in range(it):
                targets=[]
                for i,s in A:
                    j=wrong[i] if mis else i
                    if len(s)==1:targets.append(Y[j].mean(0));continue
                    p=np.stack([feat(q,mode) for q in s])@W
                    cost=np.mean((segs[j]-p[None])**2,axis=(1,2));a=np.exp(-(cost-cost.min())/temp);a/=a.sum()
                    targets.extend(np.sum(a[:,None,None]*segs[j],axis=0))
                W=inv@(np.stack(targets)*roww[:,None])
            return W
        candidates=[]
        for reg in (.01,.1,1.):
            for temp in (.05,.2,1.):
                for it in (0,2,5):
                    W=fit(reg,temp,it);res=metrics(B,W,mode);candidates.append((res['correct']-res['wrong'],res['mean_margin'],reg,temp,it,W))
        win=max(candidates,key=lambda x:(x[0],x[1],-x[4]));_,_,reg,temp,it,W=win
        real=metrics(H,W,mode);rev=metrics(H,W,mode,reversed_motion=True)
        assert np.max(abs(np.asarray(real['margins'])+np.asarray(rev['margins'])))<1e-10
        sham=fit(reg,temp,it,mis=True)
        out[mode]=dict(lambda_=reg,temp=temp,iterations=it,cal=metrics(B,W,mode),held=real,held_reversed_motion=rev,mispaired_fit=metrics(H,sham,mode),wrong_held_clip=metrics(H,W,mode,mispaired=True))
    selected=max(out,key=lambda a:(out[a]['cal']['correct']-out[a]['cal']['wrong'],out[a]['cal']['mean_margin']))
    return dict(seed=seed,qualified=True,counts=[len(A),len(B),len(H)],fit_compounds=sum(len(s)==2 for i,s in A),held_clips=len(set(i for i,s in H)),held_actor_groups=len(set(rs[i]['group'] for i,s in H)),selected=selected,arms=out)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--limit',type=int);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    rs,manifest=rows(a.assets,a.limit);rs=[dict(r,bins=z) for r in rs if (z:=physical_bins(r)) is not None]
    native=Native(a.assets,237101);phrases=sorted({w for r in rs for q in r['captions'] if (s:=split(q)) is not None for w in s})
    tokens={q:tuple(native.ids(q)) for q in phrases};views={q:unit(np.asarray(native.views(tokens[q])).sum(0)) for q in phrases};assert native.pins()==native.initial
    panels=[]
    for seed in range(237101,237152,10):
        r=run(seed,rs,tokens,views);panels.append(r);print(seed,r.get('counts'),r.get('selected'),{k:(z['held']['correct'],z['held']['wrong'],z['mispaired_fit']['correct'],z['wrong_held_clip']['correct']) for k,z in r.get('arms',{}).items()},flush=True)
    a.out.write_text(json.dumps(dict(scope='explicit temporal connector real human captions; weak soft monotone alignment to 6 physical trajectory bins; actor-separated held original vs clause reversal; actual source negative controls; no frame labels or speech claim',source='https://doi.org/10.1089/big.2016.0028',research=['https://arxiv.org/abs/2407.15408','https://arxiv.org/abs/2608.01392','https://aclanthology.org/2020.acl-main.231/'],manifest=manifest,qualified_clips=len(rs),phrases=len(phrases),panels=panels,complete=True),indent=2,sort_keys=True)+'\n')
