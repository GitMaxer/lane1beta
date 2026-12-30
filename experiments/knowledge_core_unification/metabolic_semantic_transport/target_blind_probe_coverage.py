"""Retrospective target-blind probe selection on exact RFC27 corner tapes.
Leave one metabolic CORNER out of selection. All eight equal-dose
axial actions measured historically; this assesses coverage, not inverse
role prediction or actual cost savings or new acquisition."""
from pathlib import Path
import numpy as np
import hashlib,json,itertools,resource
from transport import (DEV,HOLD,CORNERS,SPARSE,DOSE,DETECT,ThresholdTape,
                       effect,rms,action_rows,need,exact_repeat)
from experiment27 import SCHEMA,SCOPE

def project(Y,g):
    _,s,V=np.linalg.svd(Y,full_matrices=False)
    V=V[s>max(Y.shape)*np.finfo(float).eps*s[0]]
    return g-(g@V.T)@V

def greedy(Y,n,normalize):
    # Prior states concatenated as separate observed response blocks.
    norm=np.linalg.norm(Y,axis=1)
    if normalize:Y=Y/np.maximum(norm[:,None],1e-30)
    picked=[]
    for i in range(n):
        scores=[-1. if k in picked else np.linalg.norm(Y[k] if not picked else project(Y[picked],Y[k])) for k in range(len(Y))]
        picked.append(int(np.argmax(scores)))
    return tuple(sorted(picked))

def score(Y,ids):
    mask=[k for k in range(len(Y))if k not in ids];r=np.stack([project(Y[list(ids)],Y[k])for k in mask])
    n=np.linalg.norm(Y[mask]);return float(np.linalg.norm(r)/n)

def selftest():
    e=np.eye(4);assert greedy(np.vstack((e[0]*2,e[0],e[1],e[2])),3,False)==(0,2,3)
    assert score(e,(0,1))==1.
    assert score(np.vstack([e[0],e[0],e[1],e[1]]),(0,2))==0.
    return 3

def run(path):
    raw=path.read_text();h=hashlib.sha256(raw.encode()).hexdigest()
    need(h=="a8121987d7123a63b3a6553ce3f0335f7728ecf0da8549bc0ef513b75bd126dd","exact archive")
    prefix=json.dumps(dict(schema=SCHEMA,scope=SCOPE),separators=(",",":"))[:-1]+',"owners":['
    need(raw.startswith(prefix),"schema");pos=len(prefix);dec=json.JSONDecoder();rows=[]
    keys=[k for k,a in action_rows().items()if abs(np.sum(a*a)-DOSE)<=1e-14]
    need(len(keys)==8,"equal dose")
    fixed=tuple(i for i,k in enumerate(keys)if k in SPARSE)
    need(len(fixed)==4,"fixed")
    for i,seed in enumerate(DEV+HOLD):
        x,pos=dec.raw_decode(raw,pos);need(x["seed"]==seed,"owner")
        Y={}
        for c in CORNERS:
            A=x["arms"][c];z=ThresholdTape.decode(A["off"])
            need(exact_repeat(z,ThresholdTape.decode(A["off_repeat"])),"OFF repeat")
            ts=[ThresholdTape.decode(A[k])for k in keys]
            need(all(abs(t.trace.cost-DOSE)<=1e-14 for t in ts),"same dose")
            Y[c]=np.stack([effect(z.trace,t.trace)for t in ts])
        for c in CORNERS:
            # Remove entire test state from selection. Same owner remains.
            P=np.concatenate([Y[s]for s in CORNERS if s!=c],axis=1)
            for n in (4,6):
                a=greedy(P,n,False);b=greedy(P,n,True)
                all_scores=[score(Y[c],ids)for ids in itertools.combinations(range(8),n)]
                rows.append(dict(seed=seed,held_state=c,n=n,prior_amplitude_selected=a,prior_direction_selected=b,
                    amplitude=score(Y[c],a),direction=score(Y[c],b),fixed=score(Y[c],fixed)if n==4 else None,
                    uniform_expected=float(np.mean(all_scores)),uniform_min=float(np.min(all_scores)),uniform_max=float(np.max(all_scores)),
                    target_probe_detectable=sum(rms(g)>=DETECT for g in Y[c])))
        del x
        if i+1<len(DEV+HOLD):need(raw[pos]==",","separator");pos+=1
    need(raw[pos:]==']}','terminal')
    summary={}
    for split,seeds in (("dev",DEV),("hold",HOLD)):
        for n in (4,6):
            R=[r for r in rows if r["seed"]in seeds and r["n"]==n]
            kk=["amplitude","direction","uniform_expected","uniform_min","uniform_max"]+(["fixed"]if n==4 else [])
            summary[split+str(n)]=dict(contexts=len(R),mean_relative={k:float(np.mean([r[k]for r in R]))for k in kk},
              beats_uniform={k:sum(r[k]<r["uniform_expected"]for r in R)for k in ["amplitude","direction"]},
              detectable=sum(r["target_probe_detectable"]for r in R))
    return dict(scope="same-owner held metabolism corner, no reference roles/identity; response span coverage only; residual denominator unselected actions varies; no physical action mixture or measured acquisition speed",tests=selftest(),raw_sha=h,keys=keys,summary=summary,rows=rows,peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=="__main__":
 print(json.dumps(run(Path(__import__("sys").argv[1])/"rfc27-native.json"),sort_keys=True))
