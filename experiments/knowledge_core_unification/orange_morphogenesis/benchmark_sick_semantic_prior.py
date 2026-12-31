"""M67 human semantic pair learning on SICK, with independent official
TRIAL selection and TEST, additional exact-text-novel subset audit.
Non-commercial use under source license; no raw text or weights published.
"""
from pathlib import Path
import argparse,json
from hashlib import sha256
import numpy as np
from scipy.stats import spearmanr
from .sick_semantic_prior import load,encode_texts,train_prior,embed_numpy,SICK_SHA
from .benchmark_scope_operator import Native,ASSETS
from .benchmark_bpe_geometry_acquisition import feature
from .local_dendritic_intervention import unit
def run(rows,n,seed,save):
    fit_text=set(t for a,b,*_ in rows['TRAIN'] for t in (a,b));texts=sorted(set(t for part in rows.values() for a,b,*_ in part for t in (a,b)))
    _,_,vocab=encode_texts(sorted(fit_text),n)
    ids,encoded,_=encode_texts(texts,n,vocab)
    native={t:unit(feature(n.views(ids[t]),'position_map')) for t in texts}
    rng=np.random.default_rng(seed);random=rng.normal(size=(len(vocab),64)).astype(np.float32)/8.
    arms={'native':native,'lexical_random':dict(zip(texts,embed_numpy(texts,encoded,random)))}
    selected={}
    for name,shuffle in [('learned',False),('shuffled_label',True)]:
        table,history,epoch=train_prior(rows,encoded,vocab,seed,shuffled=shuffle);w=table.weight.detach().cpu().numpy().copy();arms[name]=dict(zip(texts,embed_numpy(texts,encoded,w)));selected[name]=dict(epoch=epoch,trial_history=history)
        if not shuffle and save:
            # Private workspace artifact, not repo; corpus-derived weights
            # remain scoped to non-commercial licensed research.
            wpath=save/f'sick_prior_{seed}.npz';np.savez_compressed(wpath,weights=w,keys=np.array([json.dumps(k) for k,v in sorted(vocab.items(),key=lambda z:z[1])]),source=np.array(SICK_SHA))
            selected[name]['private_weight_sha']=sha256(wpath.read_bytes()).hexdigest()
    result={}
    for name,emb in arms.items():
        def score(part):return np.array([float(emb[a]@emb[b]) for a,b,*_ in part])
        trial=rows['TRIAL'];tr=score(trial);gold=np.array([r[2] for r in trial]);coef=np.linalg.lstsq(np.c_[tr,np.ones(len(tr))],gold,rcond=None)[0]
        metrics={}
        for part,rr in [('official_test',rows['TEST']),('unseen_both', [r for r in rows['TEST'] if r[0] not in fit_text and r[1] not in fit_text])]:
            pred=score(rr);y=np.array([r[2] for r in rr]);cal=np.clip(pred*coef[0]+coef[1],1,5)
            metrics[part]=dict(n=len(rr),pearson=float(np.corrcoef(pred,y)[0,1]),spearman=float(spearmanr(pred,y).statistic),calibrated_mse=float(np.mean((cal-y)**2)),contradictions_high_similarity=sum(int(p>.8 and r[3]=='CONTRADICTION') for p,r in zip(pred,rr)))
        result[name]=dict(metrics=metrics,trial_calibration=coef.tolist(),selection=selected.get(name))
    assert n.initial==n.pins();return dict(seed=seed,vocab=len(vocab),unique_texts=len(texts),fit_unique_texts=len(fit_text),result=result)
if __name__=='__main__':
    c=argparse.ArgumentParser();c.add_argument('--assets',type=Path,required=True);c.add_argument('--sick',type=Path,required=True);c.add_argument('--save',type=Path);c.add_argument('--out',type=Path,required=True);a=c.parse_args();rows=load(a.sick);results=[]
    for seed in (67101,67111):
        n=Native(a.assets,seed);r=run(rows,n,seed,a.save);results.append(r);print(r,flush=True)
    a.out.write_text(json.dumps(dict(scope='noncommercial SICK human semantic relatedness corpus, official train/trial/test; 64D learned token geometry vs random and shuffled label',source='https://aclanthology.org/L14-1314/',mirror='https://gitlab.liris.cnrs.fr/sduffner/sentencesim/-/tree/main/datasets/sick',license='CC BY-NC-SA 3.0',source_sha=SICK_SHA,panels=results),indent=2,sort_keys=True)+'\n')
