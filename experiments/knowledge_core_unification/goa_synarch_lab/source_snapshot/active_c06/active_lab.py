import argparse,hashlib,itertools,json,time
from pathlib import Path
import numpy as np
from c05 import P,N,U,generate,solver,make_receipt,verify_receipt

MODES=("clean","independent","common","stale_marked","stale_silent","aliased")
POLICIES=("extension","plex2","quasi80","topology")
PAIRS=8
VERSION="current"

class Port:
    """Synthetic external measurement boundary; caller sees only observation tuples.
    Generator/evaluator may access latent truth, not decision functions.
    """
    def __init__(self,a,t,stale,seed,mode):
        rng=np.random.default_rng(seed);self._rows={};self.calls=0
        for i,j in itertools.combinations(range(len(a)),2):
            # draw streams shared across sensor modes
            err=rng.random(3)<.12; absent=rng.random(2)<.10
            for source in range(2):
                v=P if t[i,j] else N
                if mode=="independent" and err[source]:v=-v
                if mode=="common" and err[2]:v=-v
                if mode in ("stale_marked","stale_silent"):v=P if stale[i,j] else N
                root=0 if mode=="aliased" else source
                version="old" if mode=="stale_marked" else VERSION
                self._rows[(i,j,source)]=(U if absent[source] else int(v),root,version)
    def measure(self,pair,source):
        self.calls+=1
        if pair is None:return (U,source,VERSION)
        return self._rows[(*pair,source)]

def verify(x,y):
    if x[2]!=VERSION or y[2]!=VERSION:return U,"stale"
    if x[1]==y[1]:return U,"aliased"
    if U in (x[0],y[0]):return U,"absent"
    if x[0]!=y[0]:return U,"disagree"
    return x[0],"agreed"

def candidates(a,used):
    return [(i,j) for i,j in itertools.combinations(range(len(a)),2) if a[i,j]==U and (i,j) not in used]

def rank(a,used,policy):
    opts=candidates(a,used); n=len(a)
    if not opts:return [],dict(states=0,pairs=0,preprocessing=0,rank_ops=0,extension_pairs=0)
    # topology: common known-positive neighbours and total positive degree; no implicit missing positives
    pos=a==P; np.fill_diagonal(pos,False);deg=pos.sum(1); common=pos.astype(np.int16)@pos.astype(np.int16).T
    # count scalar multiply-add terms in this common identical precompute, separate from search
    work=dict(states=0,pairs=0,preprocessing=n*n,rank_ops=n**3,extension_pairs=0)
    priority={}
    if policy in ("extension","plex2","quasi80"):
        mode="clique" if policy=="extension" else policy
        r=solver(a,mode,384,"exact",1024)
        work['states']+=r['states'];work['pairs']+=r['pairs'];work['preprocessing']+=r['preprocessing_pairs']
        g=set(r['group'])
        if policy=="extension":
            # strong exact-compatibility extension: favor vertices with minimum unknowns
            for v in set(range(n))-g:
                states=[a[v,u] for u in g];work['extension_pairs']+=len(states)
                if N in states:continue
                missing=sum(x==U for x in states)
                for u in g:
                    p=tuple(sorted((u,v)))
                    if a[p]==U and p not in used:priority[p]=(3,-missing)
        else:
            for i,j in itertools.combinations(sorted(g),2):
                if a[i,j]==U and (i,j) not in used:priority[(i,j)]=(3,0)
    opts.sort(key=lambda p:(priority.get(p,(0,0)),int(common[p]),int(deg[p[0]]+deg[p[1]]),-p[0],-p[1]),reverse=True)
    return opts,work

def execute(a,port,policy,adaptive=True,seed=0):
    before=hashlib.sha256(a.tobytes()).hexdigest();overlay=a.copy();used=set();observations=[];work={k:0 for k in ("states","pairs","preprocessing","rank_ops","extension_pairs")}
    plan=[]
    if not adaptive and policy!="random":
        plan,w=rank(overlay,used,policy)
        for k in work:work[k]+=w[k]
    if policy=="random":
        plan=candidates(a,used);np.random.default_rng(seed).shuffle(plan)
    for step in range(PAIRS):
        if adaptive and policy!="random":
            plan,w=rank(overlay,used,policy)
            for k in work:work[k]+=w[k]
        pair=next((p for p in plan if p not in used),None)
        x=port.measure(pair,0);y=port.measure(pair,1);value,status=verify(x,y)
        if pair is not None:
            used.add(pair)
            if value!=U:
                assert a[pair]==U and overlay[pair]==U
                i,j=pair;overlay[i,j]=overlay[j,i]=value
        observations.append(dict(pair=pair,values=[x,y],accepted=value,status=status))
    assert port.calls==2*PAIRS and before==hashlib.sha256(a.tobytes()).hexdigest()
    assert np.array_equal(a[a!=U],overlay[a!=U])
    final=solver(overlay,"clique",2000000)
    # receipt contains only observed pair rows, immutable original authority + temporary overlay.
    rec=make_receipt(overlay,final,"proposal_only"); assert verify_receipt(overlay,rec,"proposal_only")
    return dict(observations=observations,work=work,final=final,overlay=overlay)

def evaluate(a,t,r):
    g=r["final"]["group"];ps=list(itertools.combinations(g,2));bad=sum(not t[p] for p in ps)
    updates=[o for o in r["observations"] if o["accepted"]!=U and o["pair"] is not None]
    false=sum((o["accepted"]==P)!=bool(t[o["pair"]]) for o in updates)
    pos=sum(o["accepted"]==P for o in updates);neg=sum(o["accepted"]==N for o in updates)
    return dict(size=len(g),utility=len(g) if not bad else 0,bad=int(bad>0),false_attestations=false,
                positive=pos,negative=neg,complete=r["final"]["complete"],used_overlay_pairs=sum(a[p]==U for p in ps))

def fit_policy(rng,n,fit):
    scores={p:[] for p in POLICIES}
    # FIT only uses observed revealed status (not truth), via withholding known pairs.
    for kind in ("dense","partial","sparse","biased"):
        for i in range(fit):
            a,_,_=generate(rng,n,kind);b=a.copy()
            for u,v in itertools.combinations(range(n),2):
                if a[u,v]!=U and rng.random()<.30:b[u,v]=b[v,u]=U
            class FitPort:
                def __init__(self):self.calls=0
                def measure(self,pair,source):
                    self.calls+=1;return (U if pair is None else int(a[pair]),source,VERSION)
            for p in POLICIES:
                r=execute(b,FitPort(),p,False)
                scores[p].append(len(r["final"]["group"]))
    return max(POLICIES,key=lambda p:(sum(scores[p]),-POLICIES.index(p))),scores

def run(seed,n,fit,held):
    rng=np.random.default_rng(seed);best,fit_scores=fit_policy(rng,n,fit);rows=[]
    for kind in ("dense","partial","sparse","biased"):
        for i in range(held):
            a,t,stale=generate(rng,n,kind);s=int(rng.integers(2**32));base=solver(a,"clique",2000000);assert base['complete']
            for mode in MODES:
                for p,ad in [(p,x) for p in POLICIES for x in (True,False)]+[("random",False)]:
                    port=Port(a,t,stale,s,mode);r=execute(a,port,p,ad,s);ev=evaluate(a,t,r)
                    o=r.pop("overlay");r["final"].pop("wall_ns")
                    rows.append(dict(kind=kind,world=i,mode=mode,policy=p,adaptive=ad,fit_static=(p==best and not ad),base=len(base["group"]),evaluation=ev,**r))
    digest=hashlib.sha256(json.dumps(rows,sort_keys=True,default=lambda v:v.item()).encode()).hexdigest()
    return dict(seed=seed,n=n,fit=fit,held=held,fit_best=best,fit_scores=fit_scores,rows=rows,digest=digest)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--seed",type=int,default=2027010263);p.add_argument("--n",type=int,default=18);p.add_argument("--fit",type=int,default=12);p.add_argument("--held",type=int,default=16);p.add_argument("--output",default="result.json")
    x=p.parse_args();out=run(x.seed,x.n,x.fit,x.held);Path(x.output).write_text(json.dumps(out,indent=2,default=lambda v:v.item()));print(out["digest"],out["fit_best"])
