"""A35 unseen target-type adaptation from independent observed contexts.

Withhold random target types from FIT rows; context columns are calibrated
on known types only. External corpus first-half contexts construct unseen
C, disjoint later-half held labels evaluate transfer to known references.
"""
from pathlib import Path
import argparse,json,collections
import numpy as np
from scipy import sparse
import torch
from ziwago.core.sdr import CompositionalVSABPEEncoder
from .benchmark_blue_hmt_roles import ASSETS,UD,verify,unit
from .benchmark_context_geometry import TRAIN,sentences,counts,held_labels
from .factor_context_chart import ContextChart,ContextFactor

def score(ref,new,ref_ids,ids,labels):
    A=unit(new[ids]);B=unit(ref[ref_ids]);s=A@B.T
    i=s.argmax(1);actual=np.asarray([labels[t]for t in ids]);guess=np.asarray([labels[t]for t in ref_ids])[i]
    by={p:float(np.mean(actual[actual==p]==guess[actual==p]))for p in np.unique(actual)}
    return dict(n=len(ids),top1=float(np.mean(actual==guess)),macro_top1=float(np.mean(list(by.values()))),classes=by)

def run(seed,assets):
    rng=np.random.default_rng(seed);vp=assets/"data/gpt2/vocab.json";mp=assets/"data/gpt2/merges.txt";verify(vp,ASSETS["vocab.json"]);verify(mp,ASSETS["merges.txt"])
    enc=CompositionalVSABPEEncoder(str(vp),str(mp),seed=seed);v=enc.vocab_size
    fit=sentences(assets/"ud-ewt/en_ewt-ud-train.conllu",TRAIN,enc);X,F=counts(fit,v);eligible=np.flatnonzero(np.asarray(X.sum(1)).ravel()>=8)
    unseen=rng.choice(eligible,size=len(eligible)//4,replace=False);known=np.setdiff1d(eligible,unseen)
    chart=ContextChart.fit(X[known],F,v,seed=seed);dense=ContextFactor.fit(X[known],64,seed+10)
    ref=chart.encode(X);raw_ref=dense.encode(X)[0]
    results={}
    for src,sha in UD.items():
        ss=sentences(assets/f"ud-{src}"/f"en_{src}-ud-test.conllu",sha,enc)
        # Entire first half sentences supply new type observations only;
        # labels for all references/new types extracted only from later half.
        A,_=counts(ss[:len(ss)//2],v,F);lab=held_labels(ss[len(ss)//2:],set(map(int,eligible)))
        obs=chart.encode(A);raw_new,raw_mass,raw_ok=dense.encode(A)
        # require actual evidence from both directional arms, no hidden
        # fill, same eligible new rows for dense and factor.
        mask=(obs.mass[0]>=2)&(obs.mass[1]>=2)&obs.observed[0]&obs.observed[1]&obs.observed[2]&raw_ok
        ids=np.asarray(sorted(t for t in unseen if t in lab and mask[t]),int);ref_ids=np.asarray(sorted(t for t in known if t in lab and ref.observed[0][t]and ref.observed[1][t]and ref.observed[2][t]),int)
        possible=sum(t in lab for t in unseen)
        if len(ids)==0 or len(ref_ids)==0:
            results[src]=dict(possible=possible,n=0,refs=len(ref_ids));continue
        # Observed source correction fixture: replace LEFT half-source
        # context by alternate even-sentence prefix from that same first
        # half; right source observations untouched. Canonical recompute.
        alt,_=counts(ss[:len(ss)//2:2],v,F);l=chart.left_mask
        corrected=A@sparse.diags((~l).astype(float))+alt@sparse.diags(l.astype(float));updated=chart.encode(corrected.tocsr())
        assert np.array_equal(obs.values[:,24:48],updated.values[:,24:48])
        results[src]=dict(possible=possible,n=len(ids),refs=len(ref_ids),factor=score(ref.values,obs.values,ref_ids,ids,lab),
            dense=score(raw_ref,raw_new,ref_ids,ids,lab),protected_right_coordinates=24*len(ids))
    return dict(seed=seed,fit_known=len(known),withheld=len(unseen),results=results)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);rows=[]
    for seed in (9901,9902,9903):
        q=run(seed,a.assets);rows.append(q);print(seed,q["results"],flush=True)
        Path(__file__).with_name("A35_RESULTS.json").write_text(json.dumps(dict(scope="real target-type held-out context adaptation, separate held labels, fixed FIT marginal",rows=rows,complete=len(rows)==3),indent=2,sort_keys=True)+"\n")
