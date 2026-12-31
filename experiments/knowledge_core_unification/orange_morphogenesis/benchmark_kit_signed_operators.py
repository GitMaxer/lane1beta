"""M196 grounded signed motion operators from actual whole-motion caption.
Targets are numeric body-local x/y integral and root yaw (not supplied
direction words). Learned context ngrams, no semantic role labels.
Subject-disjoint FIT/CAL/HELD; real captions, source-deranged controls.
"""
import argparse,json,re
from pathlib import Path
import numpy as np
from .benchmark_kit_motion_caption import rows,encode
from .benchmark_scope_operator import Native
from .local_dendritic_intervention import unit
from .numeric_leaf_support import threshold,qualify

def effect(r):
    p=r['position'];yaw=np.unwrap(r['rotation'][:,2]);d=np.diff(p[:,:2],axis=0)/1000.;a=(yaw[1:]+yaw[:-1])*.5
    x=np.sum(d[:,0]*np.cos(a)+d[:,1]*np.sin(a))
    y=np.sum(-d[:,0]*np.sin(a)+d[:,1]*np.cos(a))
    return np.array([x,y,yaw[-1]-yaw[0]],float)

def features(q,mode):
    w=re.findall(r"[a-z]+(?:'[a-z]+)?",q.lower())
    if mode=='word_sparse':return tuple('u:'+x for x in w)
    return tuple('u:'+x for x in w)+tuple('b:'+x+'|'+y for x,y in zip(w,w[1:]))+tuple('t:'+x+'|'+y+'|'+z for x,y,z in zip(w,w[1:],w[2:]))

def run(seed,rs,cache):
    groups=sorted({r['group'] for r in rs});rng=np.random.default_rng(seed);groups=list(rng.permutation(groups));nf=max(1,int(.6*len(groups)));nc=max(1,int(.2*len(groups)))
    sets=[set(groups[:nf]),set(groups[nf:nf+nc]),set(groups[nf+nc:])]
    split={k:[i for i,r in enumerate(rs) if r['group'] in g] for k,g in zip(('fit','cal','held'),sets)}
    fi,ca,he=(split[k] for k in ('fit','cal','held'))
    Y=np.stack([effect(r) for r in rs]);dead=np.array([.35,.35,np.pi/4])
    truth=np.where(abs(Y)>=dead,np.sign(Y),0).astype(int);scale=np.maximum(np.std(Y[fi],axis=0),dead)
    caps={i:[q for q in r['captions'] if q in cache] for i,r in enumerate(rs)}
    def cr(k):return [(i,q) for i in split[k] for q in caps[i]]
    A,B,C=(cr(k) for k in ('fit','cal','held'))
    if min(map(len,(A,B,C)))<8:return dict(seed=seed,qualified=False)
    ai,bi,ci=(np.array([i for i,q in z]) for z in (A,B,C));wt=np.sqrt([1/len(caps[i]) for i in ai]);yt=Y[ai]/scale
    vocab={}
    for mode in ('word_sparse','context_sparse'):
        vv=sorted({v for _,q in A for v in features(q,mode)});vi={v:i for i,v in enumerate(vv)};df=np.zeros(len(vv))
        for _,q in A:
            for t in set(features(q,mode)):df[vi[t]]+=1
        vocab[mode]=(vi,np.log((len(A)+1)/(df+1))+1)
    import hashlib
    vi=vocab['context_sparse'][0]
    H=np.stack([np.random.default_rng((seed+int(hashlib.sha256(t.encode()).hexdigest()[:16],16))%(2**63)).choice((-1.,1.),size=512) for t in vi])
    def cue(q,mode):
        if mode in ('native64','native_position64','hdc512'):return np.asarray(cache[q][mode])
        key='word_sparse' if mode=='word_sparse' else 'context_sparse';vi,idf=vocab[key];v=np.zeros(len(vi))
        for t in features(q,key):
            if t in vi:v[vi[t]]+=1
        v*=idf
        if mode.startswith('context_hdc'):v=v@H[:,:int(mode[11:])]
        return unit(v) if np.linalg.norm(v)>0 else v
    def score(p,idx):
        t=Y[idx]/scale;e=np.mean((p-t)**2,axis=0);h=np.sign(p);lab=truth[idx]
        return dict(n=len(idx),mse=[float(v) for v in e],direction_when_active=[int(np.sum((h[:,j]==lab[:,j])&(lab[:,j]!=0))) for j in range(3)],active=[int(np.sum(lab[:,j]!=0)) for j in range(3)])
    # Derange whole measured motion sources, not individual descriptions.
    shuffled=list(rng.permutation(fi));perm=dict(zip(shuffled,shuffled[1:]+shuffled[:1]))
    wrong=Y[[perm[i] for i in ai]]/scale
    allm={}
    for mode in ('native64','native_position64','hdc512','word_sparse','context_sparse','context_hdc128','context_hdc256','context_hdc512'):
        at=np.stack([cue(q,mode) for i,q in A]);bt=np.stack([cue(q,mode) for i,q in B]);ct=np.stack([cue(q,mode) for i,q in C]);aw=at*wt[:,None]
        def fit(l,v):return aw.T@np.linalg.solve(aw@aw.T+l*np.eye(len(A)),v*wt[:,None])
        choices=(.05,.2,1.,5.)
        # CAL separate axis gains; each uses real measured effect only.
        ls=[min(choices,key=lambda l:float(np.mean((bt@fit(l,yt)[:,j]-Y[bi,j]/scale[j])**2))) for j in range(3)]
        W=np.column_stack([fit(l,yt)[:,j] for j,l in enumerate(ls)]);S=np.column_stack([fit(l,wrong)[:,j] for j,l in enumerate(ls)])
        pb=bt@W;pc=ct@W;sh=ct@S;strict=[];gates=[]
        for j in range(3):
            # Strict physically signed predictions: use magnitude threshold
            # chosen from CAL only, with neutral or contrary sign as error.
            vals=[(float(abs(v)),float(abs(v)),int(np.sign(v)==t and t!=0)) for v,t in zip(pb[:,j],truth[bi,j])]
            gate=threshold(vals);gates.append(gate)
            result=dict(correct=0,wrong=0,neutral_false=0,refused=0,active=int(np.sum(truth[ci,j]!=0)))
            for v,t in zip(pc[:,j],truth[ci,j]):
                if not qualify(gate,float(abs(v)),float(abs(v))):result['refused']+=1
                elif np.sign(v)==t and t!=0:result['correct']+=1
                else:result['wrong']+=1;result['neutral_false']+=int(t==0)
            strict.append(result)
        allm[mode]=dict(lambda_cal=ls,gates=gates,held=score(pc,ci),source_deranged=score(sh,ci),strict=strict,cal=score(pb,bi))
    # Audit actual common directional expressions separately, not used as
    # targets. The learned effect of the phrase may be context dependent.
    words=('clockwise','counterclockwise','forward','forwards','backward','backwards','left','right')
    audits={}
    for word in words:
        xx=[(i,q) for i,q in C if word in re.findall(r'[a-z]+',q)]
        if xx:audits[word]=dict(captions=len(xx),phys_median=[float(v) for v in np.median(Y[[i for i,q in xx]],axis=0)])
    return dict(seed=seed,qualified=True,counts={k:len(v) for k,v in split.items()},held_captions=len(C),axis_thresholds=dead.tolist(),models=allm,word_physical_audit=audits)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--limit',type=int);a=p.parse_args()
    rs,manifest=rows(a.assets,a.limit);native=Native(a.assets,186101);cache=encode(native,rs,186101);panels=[]
    for seed in (196101,196111,196121,196131,196141,196151):
        v=run(seed,rs,cache);panels.append(v);print(seed,{m:z['strict'] for m,z in v.get('models',{}).items()},flush=True)
    a.out.write_text(json.dumps(dict(scope='actual human caption paired to numeric body-local x/y integrated movement and net root yaw; subject-separated context semantics; label-free physical targets, strict CAL direction; no held motion inputs',source='https://doi.org/10.1089/big.2016.0028',coordinate_reference='https://sw.pages.h2t.iar.kit.edu/mmm/core/classMMM_1_1MotionFrame.html',manifest=manifest,clips=len(rs),caption_count=len(cache),panels=panels,complete=True),indent=2,sort_keys=True)+'\n')
