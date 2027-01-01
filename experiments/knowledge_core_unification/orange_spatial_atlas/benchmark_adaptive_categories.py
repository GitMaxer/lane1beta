"""A36 adaptive unlabeled category prototypes on actual context geometry.
POS labels used only for evaluation, no category supervision.
"""
from pathlib import Path
import argparse,json,collections
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import normalized_mutual_info_score,adjusted_rand_score
import torch
from ziwago.core.sdr import CompositionalVSABPEEncoder
from .benchmark_blue_hmt_roles import ASSETS,UD,verify
from .benchmark_context_geometry import TRAIN,sentences,counts,held_labels
from .factor_context_chart import ContextChart
from .adaptive_categories import AdaptiveCategories,unit

def purity(pred,y):
    ps=np.asarray(pred);y=np.asarray(y)
    return sum(collections.Counter(y[ps==c]).most_common(1)[0][1]for c in np.unique(ps))/len(y)

def assess(support,probe,labels,model,old,old_before,updates=None):
    a=model.assign(support);b=model.assign(probe)
    return dict(n=len(a),clusters=len(model.centers),used_probe=int(len(np.unique(b))),nmi=float(normalized_mutual_info_score(labels,b)),
        ari=float(adjusted_rand_score(labels,b)),purity=float(purity(b,labels)),repeat=float(np.mean(a==b)),
        old_retention=float(np.mean(model.assign(old)==old_before)),old_anchor_exact=model.old_unchanged(),
        issued=None if updates is None else int(sum(i>=0 for i in updates)),new_issued=None if updates is None else int(sum(i>=model.old for i in updates)))

def run(seed,assets):
    rng=np.random.default_rng(seed);vp=assets/"data/gpt2/vocab.json";mp=assets/"data/gpt2/merges.txt";verify(vp,ASSETS["vocab.json"]);verify(mp,ASSETS["merges.txt"])
    enc=CompositionalVSABPEEncoder(str(vp),str(mp),seed=seed);v=enc.vocab_size
    fit=sentences(assets/"ud-ewt/en_ewt-ud-train.conllu",TRAIN,enc);X,F=counts(fit,v);eligible=np.flatnonzero(np.asarray(X.sum(1)).ravel()>=8)
    unseen=rng.choice(eligible,size=len(eligible)//4,replace=False);known=np.setdiff1d(eligible,unseen)
    chart=ContextChart.fit(X[known],F,v,seed=seed);ref=chart.encode(X)
    valid=known[ref.observed[0][known]&ref.observed[1][known]&ref.observed[2][known]]
    old=unit(ref.values[valid])
    def init(n):
        c=unit(KMeans(n_clusters=n,n_init=3,random_state=seed).fit(old).cluster_centers_);ids=(old@c.T).argmax(1)
        sums=np.stack([old[ids==i].sum(0) if np.any(ids==i) else c[i] for i in range(n)])
        return unit(sums),sums
    init32,sums32=init(32);init64,sums64=init(64)
    threshold=float(np.quantile(np.max(old@init32.T,axis=1),.1));out={}
    for src,sha in UD.items():
        ss=sentences(assets/f"ud-{src}"/f"en_{src}-ud-test.conllu",sha,enc)
        A,_=counts(ss[:len(ss)//2],v,F);B,_=counts(ss[len(ss)//2:],v,F)
        lab=held_labels(ss[len(ss)//2:],set(map(int,eligible)))
        a,b=chart.encode(A),chart.encode(B)
        ok=(a.mass[0]>=2)&(a.mass[1]>=2)&(b.mass[0]>=2)&(b.mass[1]>=2)
        for mask in a.observed+b.observed:ok&=mask
        ids=np.asarray(sorted(t for t in unseen if t in lab and ok[t]),int);labels=np.asarray([lab[t]for t in ids])
        if len(ids)<2:continue
        support=unit(a.values[ids]);probe=unit(b.values[ids]);results={};order=rng.permutation(len(support))
        for name,c,sums,mode in (("fixed32",init32,sums32,"fixed"),("fixed64",init64,sums64,"fixed"),("adaptive_frozen",init32,sums32,"freeze"),("adaptive_moving",init32,sums32,"move")):
            model=AdaptiveCategories(c,threshold,64,freeze_old=mode!="move",initial_sums=sums);before=model.assign(old);updates=None
            if mode!="fixed":
                updates=[model.observe(support[i])for i in order]
            results[name]=assess(support,probe,labels,model,old,before,updates)
        out[src]=dict(n=len(ids),metrics=results)
    return dict(seed=seed,fit_known=len(known),threshold=threshold,results=out)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);rows=[]
    for seed in (10001,10002,10003):
        q=run(seed,a.assets);rows.append(q);print(seed,q["threshold"],q["results"],flush=True)
        Path(__file__).with_name("A36_RESULTS.json").write_text(json.dumps(dict(scope="unlabeled adaptive spherical prototypes on actual unseen target context; held POS only evaluation",rows=rows,complete=len(rows)==3),indent=2,sort_keys=True)+"\n")
