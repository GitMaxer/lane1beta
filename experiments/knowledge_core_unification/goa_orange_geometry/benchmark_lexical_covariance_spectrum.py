"""Frozen FIT-only spectrum diagnostic for GEO34; no held ranking/selection."""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
from .benchmark_lexical_relation_geometry import (WN_ARCHIVE,WN_NOUN,GROUPS,RELATIONS,load_archive,lexical,make_inventory)
from .benchmark_lexical_phase_rotor import pairs
from .lexical_compact_covariance import residual_covariance
from .benchmark_lexical_compact_covariance import model_digest

def spectrum(C):
    e=np.maximum(np.linalg.eigvalsh(C),0.)[::-1];p=e/e.sum()
    return dict(effective_rank=float(1/(p@p)),entropy_rank=float(np.exp(-np.sum(p[p>0]*np.log(p[p>0])))),
       top_fraction={str(k):float(p[:k].sum())for k in (1,2,3,7,16,32,64)},smallest=float(e[-1]),largest=float(e[0]))
def run(path,result):
    old=json.loads(result.read_text())
    if old['archive']!=WN_ARCHIVE or old['member']!=WN_NOUN:raise ValueError('pinned source')
    nodes,edges,_=load_archive(path);eligible=[(a,b,r)for a,b,r in edges if nodes[a].group==nodes[b].group and nodes[a].group in GROUPS];known=set(eligible)
    ids=sorted({x for a,b,r in eligible for x in (a,b)});features={i:lexical(nodes[i])for i in ids};out=[]
    for p in old['panels']:
        fit=make_inventory(nodes,eligible,features,p['fit_groups'],p['relation'],p['seed'],240)
        if fit.sha!=p['fit_source_sha']:raise AssertionError('exact FIT inventory')
        C=residual_covariance(*pairs(fit,known))
        if model_digest(C)!=p['covariance_sha']:raise AssertionError('exact covariance digest')
        d=np.sqrt(np.maximum(np.diag(C),1e-12));R=C/d[:,None]/d[None,:]
        out.append(dict(seed=p['seed'],relation=p['relation'],covariance=spectrum(C),correlation=spectrum((R+R.T)*.5)))
    return out
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--wordnet',type=Path,required=True);a.add_argument('--result',type=Path,required=True);a.add_argument('--out',type=Path,required=True);args=a.parse_args();args.out.write_text(json.dumps(run(args.wordnet,args.result),separators=(',',':'),allow_nan=False))
