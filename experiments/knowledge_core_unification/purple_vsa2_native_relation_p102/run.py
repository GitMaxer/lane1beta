"""Input-only relation transform screen on actual recorded P89 arrays."""
import argparse, base64, gzip, hashlib, json, zipfile
from pathlib import Path
import numpy as np
from .contrast import fit as fit_contrast

STAGES=("stimulus_vector","raw_query","selected_query")
RANKS=(1,2,4,8)
RIDGES=(.01,.1,1.)
EPS=1e-8


def digest(b):
    return hashlib.sha256(b).hexdigest()


def vector(obj):
    raw=base64.b64decode(obj["b64"],validate=True)
    assert obj["dtype"]=="float32" and obj["shape"]==[64] and len(raw)==256
    assert digest(raw)==obj["sha256"]
    v=np.frombuffer(raw,"<f4").astype(float)
    assert np.isfinite(v).all() and np.linalg.norm(v)>0
    return v, obj["sha256"]


def load(path):
    with zipfile.ZipFile(path) as z:
        prompts=json.loads(z.read("free.json"))["rows"]
        with gzip.GzipFile(fileobj=z.open("postA.native.jsonl.gz")) as f:
            start=json.loads(f.readline())
            rows={x["case"]:x for line in f if "actual" in (x:=json.loads(line))}
    assert len(prompts)==len(rows)==75 and not start["target_input"]
    data={s:[] for s in STAGES}
    hashes={s:[] for s in STAGES}
    for prompt in prompts:
        x=rows[prompt["case"]]["actual"]
        assert x["verified"]
        assert x["actual_prompt_encodings"][0]==prompt["prompt_ids"]
        events=x["physical_source_events"]
        for s in STAGES:
            a=next(e for e in events if e["stage"]==s)
            if s=="stimulus_vector": assert a["ids"]==prompt["prompt_ids"]
            if s=="raw_query": assert a["prompt"]==prompt["prompt"]
            v,h=vector(a.get("vector",a.get("q")))
            data[s].append(v/np.linalg.norm(v)); hashes[s].append(h)
    # Verify the matched source pairing from prompt syntax, not answer labels.
    for i in range(4):
        rows0=prompts[18*i:18*i+18]
        def actors(row):
            text=row["prompt"].split(".")[0].split(": ")[-1]
            chunks=text.split()
            return chunks[-4],chunks[-3],chunks[-1]
        a,b,c=actors(rows0[0]); d,e,f=actors(rows0[9])
        assert (a,b,c)==(f,e,d)
        assert all(actors(x)==(a,b,c) for x in rows0[:9])
        assert all(actors(x)==(d,e,f) for x in rows0[9:])
    return {s:np.array(v) for s,v in data.items()},hashes


def pairs(group,mode):
    n=group*18
    if mode=="order":return [(n+i,n+9+i) for i in range(9)]
    return [(n+d+j,n+d+j+3) for d in (0,9) for j in range(3)]


def lookup(X,pairs):
    a,b=zip(*pairs,strict=True)
    return X[list(a)],X[list(b)]


def symmetric(a,b):
    return np.concatenate([a,b]),np.concatenate([b,a])


def reflection(a,b,rank):
    center=np.mean(np.concatenate([a,b]),axis=0)
    # Difference axes of a paired involution; orthogonal complement unchanged.
    _,_,vt=np.linalg.svd(a-b,full_matrices=False)
    u=vt[:rank].T
    return lambda x,d: x-2*((x-center)@u)@u.T


def ridge(a,b,alpha):
    x,y=symmetric(a,b)
    # Intercept + regularized residual relative to identity.
    mu=x.mean(0);z=x-mu;r=y-x;rm=r.mean(0)
    w=z.T@np.linalg.solve(z@z.T+alpha*np.eye(len(z)),r-rm)
    return lambda x,d: x+rm+(x-mu)@w


def procrustes(a,b):
    x,y=symmetric(a,b)
    mu=x.mean(0);x=x-mu;y=y-mu
    u,_,vt=np.linalg.svd(x.T@y+.1*np.eye(x.shape[1]),full_matrices=False)
    w=u@vt
    return lambda x,d:(x-mu)@w+mu


def walk(fn,a,b):
    return np.concatenate([fn(a,1),fn(b,-1)]),np.concatenate([b,a])


def error(fn,a,b):
    x,y=walk(fn,a,b)
    return float(np.mean(np.sum((x-y)**2,axis=1)))


def train(a,b,va,vb,followup=True):
    models={"identity":lambda x,d:x,"translation":lambda x,d:x+d*(b-a).mean(0),
            "procrustes":procrustes(a,b)}
    rr=[(error(reflection(a,b,k),va,vb),k) for k in RANKS]
    rk=min(rr)[1]
    aa=[(error(ridge(a,b,k),va,vb),k) for k in RIDGES]
    reg=min(aa)[1]
    models["reflection"]=reflection(a,b,rk)
    models["ridge"]=ridge(a,b,reg)
    params={"rank":rk,"ridge":reg}
    if followup:
        candidates=[fit_contrast(a,b,k) for k in (0,*RANKS)]
        best=min(candidates,key=lambda op:(error(lambda x,d:op.apply(x),va,vb),op.rank))
        models["midpoint_reflection"]=lambda x,d:best.apply(x)
        params["midpoint_rank"]=best.rank
    return models,params


def score(fn,X,pp,group):
    a,b=lookup(X,pp);x,y=walk(fn,a,b)
    targets=np.array([v for _,v in pp]+[u for u,_ in pp])-18*group
    dist=np.sum((x[:,None,:]-X[None,18*group:18*(group+1),:])**2,axis=-1)
    wins=dist-dist.min(axis=1)[:,None]<=EPS
    err=np.sum((x-y)**2,axis=1)
    return dict(n=len(x),mse=float(np.mean(err)),
                correct=int(np.sum(wins[np.arange(len(x)),targets]&(wins.sum(1)==1))),
                tied=int(np.sum(wins.sum(1)>1)),wrong=int(np.sum((wins.sum(1)==1)&~wins[np.arange(len(x)),targets])))


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("archive",type=Path)
    cli.add_argument("--baseline",action="store_true")
    args=cli.parse_args()
    X,hashes=load(args.archive)
    X["combined192"]=np.concatenate([X[s] for s in STAGES],axis=1)/np.sqrt(3)
    results={"archive_sha256":digest(args.archive.read_bytes()),"stages":{},
             "scope":"historical authored P89 prompt groups, no new native run"}
    for stage,x in X.items():
        by={}
        for mode in ("order","role"):
            fs=[]
            for g in range(4):
                val=(g+1)%4
                fit=[i for i in range(4) if i not in (g,val)]
                a,b=lookup(x,[p for i in fit for p in pairs(i,mode)])
                va,vb=lookup(x,pairs(val,mode))
                models,params=train(a,b,va,vb,not args.baseline)
                scores={k:score(fn,x,pairs(g,mode),g) for k,fn in models.items()}
                # Rerun the whole fit->selection pipeline on matched-group shuffles.
                null=[]; null_mid=[]
                for s in range(16):
                    rng=np.random.default_rng(970003+g*97+s)
                    n=len(a)//2
                    bs=np.concatenate([b[:n][rng.permutation(n)],b[n:][rng.permutation(n)]])
                    vs=vb[rng.permutation(len(vb))]
                    control,_=train(a,bs,va,vs,not args.baseline)
                    null.append(score(control["reflection"],x,pairs(g,mode),g))
                    if not args.baseline: null_mid.append(score(control["midpoint_reflection"],x,pairs(g,mode),g))
                fs.append(dict(test_group=g,fit_groups=fit,validate_group=val,params=params,
                               models=scores,shuffle_reflection_mse_median=float(np.median([n["mse"] for n in null])),
                               shuffle_reflection_best_mse=min(n["mse"] for n in null),
                               shuffle_reflection_correct_max=max(n["correct"] for n in null)))
                if null_mid:
                    fs[-1]["shuffle_midpoint_mse_median"]=float(np.median([n["mse"] for n in null_mid]))
                    fs[-1]["shuffle_midpoint_best_mse"]=min(n["mse"] for n in null_mid)
                    fs[-1]["shuffle_midpoint_correct_max"]=max(n["correct"] for n in null_mid)
            by[mode]=fs
        results["stages"][stage]=dict(
            n_unique_receipts=len(set(hashes[stage])) if stage in hashes else None,
            exact_pair_collisions={m:sum(np.array_equal(x[i],x[j]) for g in range(4) for i,j in pairs(g,m))
                                   for m in ("order","role")},
            results=by)
    print(json.dumps(results,indent=2,sort_keys=True))

if __name__=="__main__":
    main()
