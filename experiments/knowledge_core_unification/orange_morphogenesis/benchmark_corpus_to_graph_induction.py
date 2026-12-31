"""M324 source-separated semantic geometry induction from actual corpus M.
Learn a map from current observed corpus context (not word identity) to
observed WordNet parent hypervector geometry. Entire HELD synset subjects
withheld from dictionary training; their actual parent edges only offline
labels. Full 107k target competition; inferred hypotheses are NEVER admitted
as facts. Compare frequency and nearest observed corpus prototype.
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
    # One unique corpus word per synset group, no train/CAL overlap. A
    # lexical subject with no WordNet source row in M cannot enter FIT.
    candidates={'fit':{},'cal':{},'held':{}}
    for i,ss in sorted(members.items()):
        if len(ss)!=1 or len(bank._proof[i])<2 or np.linalg.norm(bank._fields[i])<=1e-12:continue
        sid=next(iter(ss));e=graph.get(sid)
        if e is None:e=set(held[sid].edges);part='held'
        else:part='cal' if int(sha256(('cal:'+sid).encode()).hexdigest()[:8],16)%5==0 else 'fit'
        targets={t for r,t in e if r=='hypernym'}
        if len(targets)!=1:continue
        parent=next(iter(targets));old=candidates[part].get(sid)
        # Choose one by number of actual independent corpus witnesses, not
        # parent or test performance. Tie lexical row order deterministic.
        if old is None or len(bank._proof[i])>len(bank._proof[old[0]]):candidates[part][sid]=(i,parent)
    rng=np.random.default_rng(324101);parts={}
    for name,v in candidates.items():
        a=sorted(v.items());cap={'fit':5000,'cal':450,'held':450}[name];a=[a[i] for i in rng.permutation(len(a))[:cap]];X=np.stack([bank._fields[i] for sid,(i,p) in a]);X=X/np.maximum(np.linalg.norm(X,axis=1,keepdims=True),1e-12);parts[name]=(X,[p for sid,(i,p) in a],[sid for sid,_ in a])
    F,fp,fs=parts['fit'];C,cp,cs=parts['cal'];H,hp,hs=parts['held'];assert not set(fs)&set(cs) and not set(fs)&set(hs) and not set(cs)&set(hs);assert all(s not in graph for s in hs);seen=set(fp);p0=Counter(fp).most_common(1)[0][0];res={}
    def baseline(X,parents):
        n=F@X.T;nearest=n.argmax(0);got=[fp[i] for i in nearest];return dict(nearest=sum(a==b for a,b in zip(got,parents)),frequency=sum(a==p0 for a in parents),total=len(parents),seen=sum(v in seen for v in parents),unseen=sum(v not in seen for v in parents))
    for k,X,pp in [('cal',C,cp),('held',H,hp)]:res[k]=baseline(X,pp)
    def scores(query,code,k=5):
        top_s=np.full((len(query),k),-np.inf,dtype=np.float32);top_i=np.full((len(query),k),-1,dtype=np.int32)
        for start in range(0,len(ids),4096):
            block=code[start:start+4096].astype(np.float32);s=query.astype(np.float32)@block.T;i=np.argpartition(s,-k,axis=1)[:,-k:];v=np.take_along_axis(s,i,axis=1);z=np.concatenate((top_s,v),axis=1);j=np.concatenate((top_i,i+start),axis=1);p=np.argpartition(z,-k,axis=1)[:,-k:];top_s=np.take_along_axis(z,p,axis=1);top_i=np.take_along_axis(j,p,axis=1)
        order=np.argsort(-top_s,axis=1);return np.take_along_axis(top_i,order,axis=1)
    def audit(q,pp,code):
        ix0=scores(q,code);truth=np.array([idx[x] for x in pp]);m=ix0==truth[:,None];mask=np.array([x in seen for x in pp]);return dict(total=len(pp),top1=int(np.sum(m[:,0])),top5=int(np.sum(np.any(m,axis=1))),seen_total=int(mask.sum()),seen_top1=int(np.sum(m[:,0]&mask)),unseen_total=int((~mask).sum()),unseen_top1=int(np.sum(m[:,0]&~mask)))
    dims={};A=np.c_[np.ones(len(F)),F];B=np.c_[np.ones(len(C)),C];Q=np.c_[np.ones(len(H)),H];G=A.T@A
    for dim in (256,512):
        code=np.random.default_rng(324000+dim).integers(0,2,size=(len(ids),dim),dtype=np.int8);code*=2;code-=1;exact=code[[idx[x] for x in fp]].astype(np.float64)/np.sqrt(dim);labels=code[[idx[x] for x in cp]].astype(np.float64)/np.sqrt(dim);opts=[]
        for strength in (0.,.25,.5):
            target=exact.copy()
            if strength:
                for j,p in enumerate(fp):
                    t={x for r,x in graph.get(p,()) if r=='hypernym'}
                    if t:target[j]+=strength*code[[idx[x] for x in sorted(t)]].astype(np.float64).mean(0)/np.sqrt(dim)
                target/=np.maximum(np.linalg.norm(target,axis=1,keepdims=True),1e-12)
            RHS=A.T@target
            for ridge in (.01,.1,1.,10.,100.):
                W=np.linalg.solve(G+ridge*np.eye(G.shape[0]),RHS);pred=B@W;pred/=np.maximum(np.linalg.norm(pred,axis=1,keepdims=True),1e-12);loss=float(np.mean(1.-np.sum(pred*labels,axis=1)));opts.append((loss,strength,ridge,W))
        l,st,reg,W=min(opts,key=lambda x:x[:3]);pred=Q@W;pred/=np.maximum(np.linalg.norm(pred,axis=1,keepdims=True),1e-12);cal=B@W;cal/=np.maximum(np.linalg.norm(cal,axis=1,keepdims=True),1e-12);dims[str(dim)]=dict(cal_loss=l,ancestor_strength=st,ridge=reg,cal=audit(cal,cp,code),held=audit(pred,hp,code));print(dim,dims[str(dim)],flush=True)
    return dict(scope='actual corpus context to observed graph parent geometry, withheld whole synset sources, independent CAL, full atlas competition and seen/unseen parent controls; no factual admission',sources=[OEWN_URL,WIKI_URL],oewn_sha=OEWN_SHA,wiki_sha=WIKI_SHA,available={k:len(v) for k,v in candidates.items()},groups={k:len(v[0]) for k,v in parts.items()},baseline=res,dimensions=dims,complete=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();x=run(a.assets);a.out.write_text(json.dumps(x,indent=2,sort_keys=True)+'\n');print(x,flush=True)
