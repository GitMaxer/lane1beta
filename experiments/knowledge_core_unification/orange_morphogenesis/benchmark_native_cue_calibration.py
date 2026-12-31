"""M151 actual native64 key geometry numerical perturbation calibration.

FIT threshold only from disjoint word identities (known and rare actual
corpus terms), not held. Known variants are Gaussian numerical noise
around same cue, not lexical paraphrases. Rare hard morphology is a
different cue identity even if semantically related.
"""
import argparse,json
from pathlib import Path
import numpy as np
from .benchmark_corpus_hdc_geometry import source,WIKI_SHA,WIKI_URL
from .benchmark_scope_operator import Native,ASSETS
from .benchmark_bpe_geometry_acquisition import feature

SIGMAS=(0.,.001,.005,.02,.05)
def run(seed,assets,vocab,ix,counts):
    n=len(vocab);rng=np.random.default_rng(seed);native=Native(assets,seed)
    def key(w):return np.asarray(feature(native.views(tuple(native.ids(w))),'position_map'),dtype=np.float64)
    keys=np.stack([key(w) for w in vocab]);keys/=np.linalg.norm(keys,axis=1,keepdims=True)
    words=rng.permutation(n)[:1024];cal_ids=words[:512];held_ids=words[512:]
    rare=sorted(w for w,k in counts.items() if k<5)
    hard=[w for w in rare if any(w.endswith(s) and len(w)>len(s)+2 and w[:-len(s)] in ix for s in ('s','es','ed','ing','ly','ness','ment','er','ers'))]
    easy=sorted(set(rare)-set(hard));rg=np.random.default_rng(151000)
    def split(a):
        s=[a[i] for i in rg.permutation(len(a))[:1024]];mid=len(s)//2;return s[:mid],s[mid:]
    ec,eh=split(easy);hc,hh=split(hard)
    def scores(a):
        a=np.asarray(a);a/=np.linalg.norm(a,axis=1,keepdims=True);out=[]
        for i in range(0,len(a),128):
            s=a[i:i+128]@keys.T;ixx=np.argmax(s,axis=1);top=s[np.arange(len(s)),ixx];two=np.partition(s,-2,axis=1)[:,-2:];out.extend(zip(ixx,top,two.max(1)-two.min(1)))
        return np.asarray(out)
    def make(ids,e,h):
        data=[]
        for sig in SIGMAS:
            arr=keys[ids]+rng.normal(0,sig,size=(len(ids),64));z=scores(arr)
            for i,(pred,score,margin) in enumerate(z):data.append((score,margin,int(pred)==ids[i],str(sig),False))
        for mode,ws in [('rare',e),('hard',h)]:
            if ws:
                for pred,score,margin in scores(np.stack([key(w) for w in ws])):data.append((score,margin,False,mode,True))
        return data
    cal=make(cal_ids,ec,hc);held=make(held_ids,eh,hh)
    c=np.asarray([(s,m,int(ok)) for s,m,ok,_,_ in cal]);best=None
    for margin in (1e-5,.0001,.001,.005,.01,.02,.05,.1,.2):
        bad=c[(c[:,1]>=margin)&(c[:,2]==0)]
        th=max(.5,float(np.nextafter(bad[:,0].max(),np.inf))) if len(bad) else .5
        good=int(np.sum((c[:,0]>=th)&(c[:,1]>=margin)&(c[:,2]==1)))
        choice=(good,-th,-margin)
        if best is None or choice>best[0]:best=(choice,th,margin)
    def audit(data,th,margin):
        d={}
        for s,m,ok,g,neg in data:
            z=d.setdefault(g,dict(total=0,accepted=0,correct=0,wrong=0));z['total']+=1
            if s>=th and m>=margin:z['accepted']+=1;z['correct']+=int(ok);z['wrong']+=int(not ok)
        return d
    assert native.pins()==native.initial
    return dict(seed=seed,vocabulary=n,known_cal=len(cal_ids),known_held=len(held_ids),rare_cal=len(ec),rare_held=len(eh),hard_cal=len(hc),hard_held=len(hh),chosen_cos=best[1],chosen_margin=best[2],cal=audit(cal,best[1],best[2]),held_fixed=audit(held,.9999,1e-5),held_calibrated=audit(held,best[1],best[2]),native_weights_frozen=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();_,_,vocab,ix,counts,_=source(a.assets);out=[]
    for seed in (148101,151101,151111):
        z=run(seed,a.assets,vocab,ix,counts);out.append(z);print(z,flush=True)
        a.out.write_text(json.dumps(dict(scope='native BPE64 numerical perturbation and rare lexical out-of-vocabulary calibration, no semantic transfer or source authority guarantee',source=WIKI_URL,archive_sha=WIKI_SHA,assets=ASSETS,panels=out,complete=len(out)==3),indent=2,sort_keys=True)+'\n')
