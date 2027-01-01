"""A34 learn local context factors (24/24/16) without POS labels in FIT."""
from pathlib import Path
import argparse,json
import numpy as np
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
import torch
from ziwago.core.sdr import CompositionalVSABPEEncoder
from .benchmark_blue_hmt_roles import ASSETS,UD,verify,unit
from .benchmark_context_geometry import TRAIN,sentences,counts,ppmi,held_labels,metric

def collapse(X,features,vocab):
    # shared unordered context factor, learned separately from directions
    C=sparse.coo_matrix((np.ones(len(features),np.float32),(np.arange(len(features)),features%vocab)),shape=(len(features),vocab)).tocsr()
    cols=np.flatnonzero(np.asarray(C.sum(0)).ravel())
    return C[:,cols]

def fit_model(X,eligible,n,seed):
    P=ppmi(X);svd=TruncatedSVD(n_components=n,n_iter=5,random_state=seed)
    svd.fit(P[eligible]);return svd,svd.transform(P)

def frame(parts,widths,weights=None):
    if weights is None:weights=np.ones(3)/3
    return np.concatenate([unit(x[:,:w])*np.sqrt(a)for x,w,a in zip(parts,widths,weights)],axis=1)

def run(seed,assets):
    vp=assets/"data/gpt2/vocab.json";mp=assets/"data/gpt2/merges.txt";verify(vp,ASSETS["vocab.json"]);verify(mp,ASSETS["merges.txt"])
    enc=CompositionalVSABPEEncoder(str(vp),str(mp),seed=seed);v=enc.vocab_size
    fit=sentences(assets/"ud-ewt/en_ewt-ud-train.conllu",TRAIN,enc);X,F=counts(fit,v);eligible=np.flatnonzero(np.asarray(X.sum(1)).ravel()>=8)
    left=F//v<2;right=~left;C=collapse(X,F,v)
    mats=(X[:,left],X[:,right],X@C)
    bases=[];parts=[]
    for i,(M,n)in enumerate(zip(mats,(32,32,16))):
        b,p=fit_model(M,eligible,n,seed+i);bases.append(b);parts.append(p)
    _,dense=fit_model(X,eligible,64,seed)
    layouts={"dense64":dense,"factor24_24_16":frame(parts,(24,24,16)),
             "factor32_16_16":frame(parts,(32,16,16)),"factor16_32_16":frame(parts,(16,32,16))}
    # FIT-only split-context geometry stability, no labels. Estimate
    # axis masses by same-type vs mismatched-type cosine gaps on independent
    # sentence halves (not held role labels). No test label in weights.
    A,_=counts(fit[::2],v,F);B=X-A
    common=eligible[(np.asarray(A.sum(1)).ravel()[eligible]>=3)&(np.asarray(B.sum(1)).ravel()[eligible]>=3)]
    pA=(A[:,left],A[:,right],A@C);pB=(B[:,left],B[:,right],B@C)
    rng=np.random.default_rng(seed);perm=rng.permutation(common)
    gaps=[]
    for i,(b,a,c,w)in enumerate(zip(bases,pA,pB,(24,24,16))):
        z=unit(b.transform(ppmi(a))[common,:w]);t=unit(b.transform(ppmi(c))[common,:w])
        # matched type stability vs independent other type; choose no
        # labels. The other permutation may contain fixed points; not tuned.
        gaps.append(float(np.mean(np.sum(z*t,axis=1)-np.sum(z*t[np.searchsorted(common,perm)],axis=1))))
    weights=np.exp(np.array(gaps)*2);weights/=weights.sum()
    layouts["factor_stability"]=frame(parts,(24,24,16),weights)
    results={}
    for src,sha in UD.items():
        ss=sentences(assets/f"ud-{src}"/f"en_{src}-ud-test.conllu",sha,enc)
        lab=held_labels(ss,set(map(int,eligible)));ids=np.asarray(sorted(lab),int)
        results[src]=dict(types=len(ids),metrics={k:metric(G,ids,lab)for k,G in layouts.items()})
    return dict(seed=seed,fit_types=len(eligible),stability_types=len(common),gaps=gaps,weights=weights.tolist(),results=results,
        basis_bytes=sum(b.components_.nbytes for b in bases),point_fp32_bytes=256)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);rows=[]
    for seed in (9801,9802,9803):
        q=run(seed,a.assets);rows.append(q);print(seed,q["weights"],{s:{k:round(v["macro_top1"],3)for k,v in c["metrics"].items()}for s,c in q["results"].items()},flush=True)
        Path(__file__).with_name("A34_RESULTS.json").write_text(json.dumps(dict(scope="FIT-only learned context factors, held POS geometric proximity, no classifier/native",rows=rows,complete=len(rows)==3),indent=2,sort_keys=True)+"\n")
