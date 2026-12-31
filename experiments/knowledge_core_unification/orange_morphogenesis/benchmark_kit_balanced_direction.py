"""M197 source-balanced physical signed operator and neutral abstention.
Independent CAL thresholds per predicted sign; report rare backward/yaw
separately instead of hiding class imbalance under majority forward.
"""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
from .benchmark_kit_motion_caption import rows,encode
from .benchmark_kit_signed_operators import effect,features
from .benchmark_scope_operator import Native
from .local_dendritic_intervention import unit
from .numeric_leaf_support import threshold,qualify

def run(seed,rs,cache):
    groups=sorted({r['group'] for r in rs});rng=np.random.default_rng(seed);groups=list(rng.permutation(groups));nf=max(1,int(.6*len(groups)));nc=max(1,int(.2*len(groups)))
    sets=[set(groups[:nf]),set(groups[nf:nf+nc]),set(groups[nf+nc:])]
    split={k:[i for i,r in enumerate(rs) if r['group'] in g] for k,g in zip(('fit','cal','held'),sets)}
    fi,ca,he=(split[k] for k in ('fit','cal','held'))
    Y=np.stack([effect(r) for r in rs]);dead=np.array([.35,.35,np.pi/4]);truth=np.where(abs(Y)>=dead,np.sign(Y),0).astype(int)
    caps={i:[q for q in r['captions'] if q in cache] for i,r in enumerate(rs)}
    def cr(k):return [(i,q) for i in split[k] for q in caps[i]]
    A,B,C=(cr(k) for k in ('fit','cal','held'))
    if min(map(len,(A,B,C)))<8:return dict(seed=seed,qualified=False)
    ai,bi,ci=(np.array([i for i,q in z]) for z in (A,B,C));source_w=1/np.array([len(caps[i]) for i in ai]);one=np.ones((len(A),1))
    vocab={}
    for mode in ('word_sparse','context_sparse'):
        vv=sorted({v for _,q in A for v in features(q,mode)});vi={v:i for i,v in enumerate(vv)};df=np.zeros(len(vv))
        for _,q in A:
            for t in set(features(q,mode)):df[vi[t]]+=1
        vocab[mode]=(vi,np.log((len(A)+1)/(df+1))+1)
    vi=vocab['context_sparse'][0]
    H=np.stack([np.random.default_rng((seed+int(hashlib.sha256(t.encode()).hexdigest()[:16],16))%(2**63)).choice((-1.,1.),size=512) for t in vi])
    def cue(q,mode):
        if mode in ('native64','hdc512'):return np.asarray(cache[q][mode])
        key='word_sparse' if mode=='word_sparse' else 'context_sparse';vi,idf=vocab[key];v=np.zeros(len(vi))
        for t in features(q,key):
            if t in vi:v[vi[t]]+=1
        v*=idf
        if mode=='context_hdc512':v=v@H
        return unit(v) if np.linalg.norm(v)>0 else v
    def qualify_predictions(pb,pc,j):
        # Scores correspond to (-1,0,+1) in order; neutral never authorized.
        def prep(p):
            rank=np.argsort(-p,axis=1);top=rank[:,0]-1;gap=p[np.arange(len(p)),rank[:,0]]-p[np.arange(len(p)),rank[:,1]];support=p[np.arange(len(p)),rank[:,0]]
            return top,gap,support
        p,m,s=prep(pb);gates={}
        for sign in (-1,1):
            vals=[(float(mm),float(ss),int(t==sign)) for z,mm,ss,t in zip(p,m,s,truth[bi,j]) if z==sign]
            # Require >=2 source-qualified CAL examples distinct clips,
            # to avoid an isolated correct annotation establishing a gate.
            gate=threshold(vals) if len(vals)>=2 else None
            if gate is not None:
                prov={int(i) for i,z,mm,ss,t in zip(bi,p,m,s,truth[bi,j]) if z==sign and t==sign and qualify(gate,float(mm),float(ss))}
                if len(prov)<2:gate=None
            gates[sign]=gate
        z,m,s=prep(pc);res=dict(true_negative=int(np.sum(truth[ci,j]==-1)),true_neutral=int(np.sum(truth[ci,j]==0)),true_positive=int(np.sum(truth[ci,j]==1)),correct_negative=0,correct_positive=0,wrong_negative=0,wrong_positive=0,neutral_false=0,refused=0,ungated_active_neg_correct=int(np.sum((z==-1)&(truth[ci,j]==-1))),ungated_active_pos_correct=int(np.sum((z==1)&(truth[ci,j]==1))))
        for h,mm,ss,t in zip(z,m,s,truth[ci,j]):
            if h==0 or not qualify(gates[h],float(mm),float(ss)):res['refused']+=1
            elif h==t:res['correct_negative' if h<0 else 'correct_positive']+=1
            else:
                res['wrong_negative' if h<0 else 'wrong_positive']+=1;res['neutral_false']+=int(t==0)
        return res,gates
    prior=[]
    for j in range(3):
        mass=np.bincount(truth[ai,j]+1,weights=source_w,minlength=3);pv=mass/mass.sum();r,g=qualify_predictions(np.tile(pv,(len(B),1)),np.tile(pv,(len(C),1)),j);prior.append(r)
    opts={}
    for mode in ('native64','hdc512','word_sparse','context_sparse','context_hdc512'):
        at=np.stack([cue(q,mode) for i,q in A]);bt=np.stack([cue(q,mode) for i,q in B]);ct=np.stack([cue(q,mode) for i,q in C])
        # Include intercept as one fixed unbound dimension; signed output
        # classes balanced using actual observed physical sign, not words.
        at=np.c_[at,one*.25];bt=np.c_[bt,np.ones(len(B))*.25];ct=np.c_[ct,np.ones(len(C))*.25]
        axes=[]
        for j in range(3):
            t=truth[ai,j]+1;targets=np.eye(3)[t];freq=np.bincount(t,weights=source_w,minlength=3)
            # If rare class not observed, cannot learn it.
            def fit(l,balance):
                sw=source_w.copy()
                if balance:sw/=np.maximum(freq[t],1e-12);sw*=source_w.sum()/sw.sum()
                w=np.sqrt(sw);aw=at*w[:,None];return aw.T@np.linalg.solve(aw@aw.T+l*np.eye(len(A)),targets*w[:,None])
            choice=[]
            for balance in (False,True):
                for l in (.05,.2,1.,5.):
                    W=fit(l,balance);p=bt@W;pred=np.argmax(p,axis=1)-1
                    # Balanced accuracy on CAL observed classes. Independent
                    # per-sign calibration later requires two clips.
                    score=np.mean([np.mean(pred[truth[bi,j]==s]==s) for s in (-1,0,1) if np.any(truth[bi,j]==s)])
                    choice.append((score,balance,l,W))
            score,balance,l,W=max(choice,key=lambda z:(z[0],-int(z[1]),-z[2]))
            res,g=qualify_predictions(bt@W,ct@W,j);axes.append(dict(cal_balanced=float(score),balanced=balance,lambda_cal=l,gates=g,held=res))
        opts[mode]=axes
    return dict(seed=seed,qualified=True,counts={k:len(v) for k,v in split.items()},held_captions=len(C),prior=prior,models=opts)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--limit',type=int);a=p.parse_args()
    rs,manifest=rows(a.assets,a.limit);native=Native(a.assets,186101);cache=encode(native,rs,186101);panels=[]
    for seed in (196101,196111,196121,196131,196141,196151):
        v=run(seed,rs,cache);panels.append(v);print(seed,{m:[z['held'] for z in rr] for m,rr in v.get('models',{}).items()},flush=True)
    a.out.write_text(json.dumps(dict(scope='balanced signed physical effect classification and per-direction CAL abstention; actual captions, subject-group separated; no hand-coded direction lexicon',source='https://doi.org/10.1089/big.2016.0028',manifest=manifest,clips=len(rs),caption_count=len(cache),panels=panels,complete=True),indent=2,sort_keys=True)+'\n')
