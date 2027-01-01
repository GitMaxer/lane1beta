"""A40 unlabeled context modes per lexical type, held occurrence POS proxy.

Fit chart from EWT contexts, train prototypes on independent sentence
halves, select number via CAL reconstruction penalty. POS withheld from
all learning; evaluation on actual occurrences only.
"""
from pathlib import Path
import argparse,json,collections
import numpy as np
from scipy import sparse
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score,normalized_mutual_info_score,roc_auc_score
import torch
from ziwago.core.sdr import CompositionalVSABPEEncoder
from .benchmark_blue_hmt_roles import ASSETS,UD,verify,unit
from .benchmark_context_geometry import TRAIN,sentences,counts,OFFSETS
from .factor_context_chart import ContextChart

def occurrences(sents,vocab,F,selected):
    col={int(x):j for j,x in enumerate(F)};rr=[];cc=[];types=[];labels=[];groups=[]
    for group,s in enumerate(sents):
        for i,(t,p)in enumerate(s):
            if t not in selected:continue
            k=len(types);types.append(t);labels.append(p);groups.append(group)
            for j,off in enumerate(OFFSETS):
                a=i+off
                if 0<=a<len(s)and s[a][0]>=0:
                    c=col.get(j*vocab+s[a][0])
                    if c is not None:rr.append(k);cc.append(c)
    X=sparse.coo_matrix((np.ones(len(rr)),(rr,cc)),shape=(len(types),len(F))).tocsr()
    return X,np.asarray(types),np.asarray(labels),np.asarray(groups)

def encode(chart,X):
    o=chart.encode(X);present=np.logical_and.reduce(o.observed)
    return unit(o.values),present

def fit_modes(x,y,seed):
    opts=[];centers={}
    for k in (1,2,3,4):
        c=unit(KMeans(n_clusters=k,n_init=3,random_state=seed+k).fit(x).cluster_centers_)
        loss=float(np.mean(1-np.max(y@c.T,axis=1)));opts.append((loss+.03*(k-1),k,loss));centers[k]=c
    best=min(opts)[1];return centers,best,opts

def auc_geometry(x,y):
    i,j=np.triu_indices(len(y),1);truth=y[i]==y[j]
    if not truth.any()or truth.all():return None
    return float(roc_auc_score(truth,np.sum(x[i]*x[j],axis=1)))

def run(seed,assets):
    vp=assets/"data/gpt2/vocab.json";mp=assets/"data/gpt2/merges.txt";verify(vp,ASSETS["vocab.json"]);verify(mp,ASSETS["merges.txt"])
    enc=CompositionalVSABPEEncoder(str(vp),str(mp),seed=seed);v=enc.vocab_size
    fit=sentences(assets/"ud-ewt/en_ewt-ud-train.conllu",TRAIN,enc);X,F=counts(fit,v);eligible=np.flatnonzero(np.asarray(X.sum(1)).ravel()>=8)
    chart=ContextChart.fit(X[eligible],F,v,seed=seed)
    frequency=collections.Counter(t for s in fit for t,p in s if t>=0)
    # Preselect by FIT frequency, not by held ambiguity or label.
    selected={t for t,n in frequency.most_common(160)if n>=40}
    A,types,_,groups=occurrences(fit,v,F,selected);z,ok=encode(chart,A);models={}
    for t in selected:
        left=np.flatnonzero((types==t)&(groups%2==0)&ok);right=np.flatnonzero((types==t)&(groups%2==1)&ok)
        if len(left)>=16 and len(right)>=8:
            models[t]=fit_modes(z[left],z[right],seed+int(t))
    results={}
    for src,sha in UD.items():
        ss=sentences(assets/f"ud-{src}"/f"en_{src}-ud-test.conllu",sha,enc)
        Q,t,y,_=occurrences(ss,v,F,set(models));q,valid=encode(chart,Q);rows=[]
        for key,(centers,best,opts)in models.items():
            idx=np.flatnonzero((t==key)&valid)
            if len(idx)<6:continue
            labels=y[idx]
            # evaluation scope: actual multiple held POS values, each
            # needs >=2 occurrences; express observed ambiguity, not label fit.
            cc=collections.Counter(labels);keep=np.array([cc[p]>=2 for p in labels]);idx=idx[keep];labels=y[idx]
            if len(idx)<6 or len(set(labels))<2:continue
            modes={}
            for name,k in (("single",1),("fixed2",2),("fixed4",4),("adaptive",best)):
                pred=(q[idx]@centers[k].T).argmax(1)
                modes[name]=dict(k=k,nmi=float(normalized_mutual_info_score(labels,pred)),ari=float(adjusted_rand_score(labels,pred)))
            rows.append(dict(n=len(idx),label_count=len(set(labels)),auc=auc_geometry(q[idx],labels),modes=modes))
        results[src]=dict(eligible_types=len(models),held_occurrences=len(t),encoded_occurrences=int(valid.sum()),ambiguous_types=len(rows),rows=rows)
    return dict(seed=seed,fit_types=len(models),selected_types=len(selected),results=results)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);rows=[]
    for seed in (10301,10302,10303):
        q=run(seed,a.assets);rows.append(q);print(seed,{s:(z["ambiguous_types"],sum(r["n"]for r in z["rows"]))for s,z in q["results"].items()},flush=True)
        Path(__file__).with_name("A40_RESULTS.json").write_text(json.dumps(dict(scope="unlabeled learned context modes per lexical type, actual held occurrence POS proxy",rows=rows,complete=len(rows)==3),indent=2,sort_keys=True)+"\n")
