"""M70 typed relatedness/congruence prior; official SICK splits and exact
novel text subset. High semantic relatedness is not entailment.
"""
from pathlib import Path
import argparse,json
from hashlib import sha256
import numpy as np
from scipy.stats import spearmanr,rankdata
from .sick_semantic_prior import load,encode_texts,embed_numpy,SICK_SHA
from .typed_semantic_prior import train,embed_halves
from .benchmark_scope_operator import Native
def auc(scores,positive):
    r=rankdata(scores);p=np.asarray(positive,bool);n=p.sum();m=len(p)-n
    return float((r[p].sum()-n*(n+1)/2)/(n*m))
def run(rows,n,seed,prior_dir):
    fit_text=set(t for a,b,*_ in rows['TRAIN'] for t in (a,b));texts=sorted(set(t for part in rows.values() for a,b,*_ in part for t in (a,b)));_,_,vocab=encode_texts(sorted(fit_text),n);_,encoded,_=encode_texts(texts,n,vocab)
    tab,h,e=train(rows,encoded,vocab,seed);w=tab.weight.detach().cpu().numpy().copy();path=prior_dir/f'sick_typed_{seed}.npz';np.savez_compressed(path,weights=w,keys=np.array([json.dumps(k) for k,v in sorted(vocab.items(),key=lambda z:z[1])]),source=np.array(SICK_SHA))
    emb=dict(zip(texts,embed_halves(texts,encoded,w)));old=np.load(prior_dir/f'sick_prior_{67101 if seed%20==1 else 67111}.npz',allow_pickle=False);assert list(old['keys'])==[json.dumps(k) for k,v in sorted(vocab.items(),key=lambda z:z[1])]
    prior=dict(zip(texts,embed_numpy(texts,encoded,old['weights'])))
    def score(rr,arm):
        if arm=='prior':return np.array([float(prior[a]@prior[b]) for a,b,*_ in rr])
        sl=slice(0,32) if arm=='relatedness' else slice(32,64)
        return np.array([float(emb[a][sl]@emb[b][sl]) for a,b,*_ in rr])
    metrics={}
    for arm in ('prior','relatedness','congruence'):
        trial=rows['TRIAL'];tr=score(trial,arm);gold=np.array([r[2] for r in trial]);coef=np.linalg.lstsq(np.c_[tr,np.ones(len(tr))],gold,rcond=None)[0]
        # Independent trial cutoff distinguishing entailment-category from
        # contradictions, not general entailment or truth.
        ix=np.array([r[3]!='NEUTRAL' for r in trial]);lab=np.array([r[3]=='ENTAILMENT' for r in trial]);cut=max(np.r_[-1.,tr[ix],1.],key=lambda t:np.mean((tr[ix]>=t)==lab[ix]))
        metrics[arm]={}
        for name,rr in [('official_test',rows['TEST']),('unseen_both',[r for r in rows['TEST'] if r[0] not in fit_text and r[1] not in fit_text])]:
            s=score(rr,arm);y=np.array([r[2] for r in rr]);ix=np.array([r[3]!='NEUTRAL' for r in rr]);lab=np.array([r[3]=='ENTAILMENT' for r in rr]);metrics[arm][name]=dict(n=len(rr),pearson=float(np.corrcoef(s,y)[0,1]),spearman=float(spearmanr(s,y).statistic),calibrated_mse=float(np.mean((np.clip(s*coef[0]+coef[1],1,5)-y)**2)),polarity_auc=auc(s[ix],lab[ix]),pair_category_accuracy=float(np.mean((s[ix]>=cut)==lab[ix])),contradiction_high=sum(int(v>.8 and r[3]=='CONTRADICTION') for v,r in zip(s,rr)))
    assert n.initial==n.pins();return dict(seed=seed,selected_epoch=e,trial_history=h,private_weight_sha=sha256(path.read_bytes()).hexdigest(),metrics=metrics)
if __name__=='__main__':
    c=argparse.ArgumentParser();c.add_argument('--assets',type=Path,required=True);c.add_argument('--prior-dir',type=Path,required=True);c.add_argument('--sick',type=Path,required=True);c.add_argument('--out',type=Path,required=True);a=c.parse_args();rows=load(a.sick);results=[]
    for seed in (70101,70111):
        n=Native(a.assets,seed);r=run(rows,n,seed,a.prior_dir);results.append(r);print(r,flush=True)
    a.out.write_text(json.dumps(dict(scope='SICK 32D relatedness +32D pair-category congruence, no directional logic or autonomous grounding',source='https://aclanthology.org/L14-1314/',source_sha=SICK_SHA,license='CC BY-NC-SA 3.0',panels=results),indent=2,sort_keys=True)+'\n')
