"""M325 broad ancestor inference rather than unseen random parent ID.
Corpus current context alone is the query. Observed WordNet source roots
provide train/cal ancestor geometry; whole withheld roots are teacher-only.
Deeper target paths use only already observed intermediate subjects. A
bounded hypothesis may be refused; no inferred relation is admitted.
"""
import argparse,json,zipfile
from pathlib import Path
from hashlib import sha256
from collections import defaultdict,Counter
import numpy as np
from .benchmark_compositional_context_authority import prepare_corpus
from .benchmark_corpus_hdc_geometry import source,WIKI_SHA,WIKI_URL
from .benchmark_oewn_relation_composition import load
from .benchmark_oewn_source_acquisition import held_rows
from .benchmark_oewn_hdc_semantic import OEWN_SHA,OEWN_URL

def run(assets):
    _,_,vocab,ix,_,_=source(assets);bank,_,_,_,_,_=prepare_corpus(assets);path=assets/'oewn'/'english-wordnet-2025-json.zip';ids,graph,sources=load(path);held=held_rows(path,ids,graph);idx={v:i for i,v in enumerate(ids)};members=defaultdict(set)
    with zipfile.ZipFile(path) as z:
        for f in z.namelist():
            if not f.startswith(('noun.','verb.','adj.','adv.')):continue
            for sid,s in json.load(z.open(f)).items():
                for w in set(t.lower() for t in s['members']):
                    if w in ix:members[ix[w]].add(sid)
    candidates={'fit':{},'cal':{},'held':{}}
    for i,ss in sorted(members.items()):
        if len(ss)!=1 or len(bank._proof[i])<2 or np.linalg.norm(bank._fields[i])<=1e-12:continue
        sid=next(iter(ss));e=graph.get(sid)
        if e is None:e=set(held[sid].edges);part='held'
        else:part='cal' if int(sha256(('cal:'+sid).encode()).hexdigest()[:8],16)%5==0 else 'fit'
        t={q for r,q in e if r=='hypernym'}
        if len(t)!=1:continue
        levels=[t];front=t;seen={sid}|t
        for depth in (2,3,4):
            nxt={v for p in front if p in graph for r,v in graph[p] if r=='hypernym'}-seen;levels.append(nxt);seen|=nxt;front=nxt
        old=candidates[part].get(sid)
        if old is None or len(bank._proof[i])>len(bank._proof[old[0]]):candidates[part][sid]=(i,levels)
    rng=np.random.default_rng(325101);parts={}
    for part,v in candidates.items():
        a=sorted(v.items());a=[a[i] for i in rng.permutation(len(a))];parts[part]=a
    code=np.random.default_rng(325512).integers(0,2,size=(len(ids),512),dtype=np.int8);code*=2;code-=1;norm=np.sqrt(512.);result={}
    def pack(a,depth):
        aa=[(sid,i,l[depth-1]) for sid,(i,l) in a if l[depth-1]];X=np.stack([bank._fields[i] for sid,i,l in aa]);X=X/np.maximum(np.linalg.norm(X,axis=1,keepdims=True),1e-12);return X,[l for sid,i,l in aa]
    def top(query):
        sv=np.full((len(query),2),-np.inf,dtype=np.float32);iv=np.full((len(query),2),-1,dtype=np.int32)
        for start in range(0,len(ids),4096):
            s=query.astype(np.float32)@code[start:start+4096].astype(np.float32).T/norm;i=np.argpartition(s,-2,axis=1)[:,-2:];v=np.take_along_axis(s,i,axis=1);z=np.concatenate((sv,v),axis=1);j=np.concatenate((iv,i+start),axis=1);p=np.argpartition(z,-2,axis=1)[:,-2:];sv=np.take_along_axis(z,p,axis=1);iv=np.take_along_axis(j,p,axis=1)
        q=np.argsort(-sv,axis=1);return np.take_along_axis(iv,q,axis=1),np.take_along_axis(sv,q,axis=1)
    def audit(q,targets,seen,th=None):
        ix0,s=top(q);hit=np.array([ids[i[0]] in y for i,y in zip(ix0,targets)]);known=np.array([bool(y&seen) for y in targets]);margin=s[:,0]-s[:,1];accept=np.ones(len(q),bool) if th is None else margin>=th;return dict(total=len(q),top1=int(hit.sum()),seen_total=int(known.sum()),seen_top1=int(np.sum(hit&known)),accepted=int(accept.sum()),accepted_correct=int(np.sum(accept&hit))),hit,margin
    for depth in (1,2,3,4):
        F,fy=pack(parts['fit'],depth);C,cy=pack(parts['cal'],depth);H,hy=pack(parts['held'],depth);seen=set().union(*fy);freq=Counter(t for y in fy for t in y).most_common(1)[0][0];n=(F@H.T).argmax(0);baseline=dict(nearest=sum(bool(fy[i]&y) for i,y in zip(n,hy)),frequency=sum(freq in y for y in hy),total=len(H),seen=sum(bool(y&seen) for y in hy));A=np.c_[np.ones(len(F)),F];B=np.c_[np.ones(len(C)),C];Q=np.c_[np.ones(len(H)),H];G=A.T@A
        def embed(ys):
            t=np.stack([code[[idx[v] for v in sorted(y)]].astype(np.float64).mean(0)/norm for y in ys]);return t/np.maximum(np.linalg.norm(t,axis=1,keepdims=True),1e-12)
        Y=embed(fy);Cy=embed(cy);RHS=A.T@Y;opts=[]
        for reg in (.01,.1,1.,10.,100.):
            W=np.linalg.solve(G+reg*np.eye(G.shape[0]),RHS);p=B@W;p/=np.maximum(np.linalg.norm(p,axis=1,keepdims=True),1e-12);loss=float(np.mean(1.-np.sum(p*Cy,axis=1)));opts.append((loss,reg,W))
        l,reg,W=min(opts,key=lambda x:x[:2]);p=B@W;p/=np.maximum(np.linalg.norm(p,axis=1,keepdims=True),1e-12);cal,hit,margin=audit(p,cy,seen);q=Q@W;q/=np.maximum(np.linalg.norm(q,axis=1,keepdims=True),1e-12);options=[]
        for th in sorted(set(margin.tolist())):
            covered=margin>=th;n1=int(covered.sum());correct=int(np.sum(covered&hit))
            if n1>=3 and correct/n1>=.8:options.append((n1,th))
        th=max(options)[1] if options else float('inf');h,_,_=audit(q,hy,seen);select,_,_=audit(q,hy,seen,th);result[str(depth)]=dict(fit_groups=len(F),cal_groups=len(C),held_groups=len(H),unique_seen_targets=len(seen),baseline=baseline,cal=cal,held=h,selective=select,threshold=th if np.isfinite(th) else None,ridge=reg);print(depth,result[str(depth)],flush=True)
    return dict(scope='current corpus to observed ancestor HDC geometry, held root teacher-only, full competition and conservative refusal; no facts',sources=[OEWN_URL,WIKI_URL],oewn_sha=OEWN_SHA,wiki_sha=WIKI_SHA,depths=result,complete=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();x=run(a.assets);a.out.write_text(json.dumps(x,indent=2,sort_keys=True)+'\n')
