"""Frozen GEO50 selected local product: known-pair hard qualification, no retuning."""
import argparse,json
from pathlib import Path
import numpy as np
from .supplied_relation_composition import *
from .benchmark_supplied_relation_composition import (REGS,prob_prediction,prob_metrics,set_prediction,pattern_metrics)
def run(root,result,out):
    d0=json.loads(result.read_text());sch,d=load(root);rows=d['train']+d['validation'];seen={r.path for r in rows};long=[r for r in d['test']if len(r.path)>3 and r.path not in seen]
    R=len(sch.types);D=6;rec=[]
    for panel in d0['panels']:
        seed=panel['seed'];fit,cal,short=split_patterns(rows,seed);known=rule_table(fit)
        trip=tuple(sorted((a,b,c)for (a,b),v in known.items()for c in v));primary=panel['primary'];inv=primary.endswith('_inverse');tri=inverse_aug(trip,sch.inverse)if inv else trip
        opts=[]
        for reg in REGS:
            for restart in (0,1):
                t,info=fit_local(tri,R,D,'product',reg,seed+restart*971);T=tensor(t,R,D,'product')
                for left in (False,True):opts.append((prob_metrics(cal,prob_prediction(cal,T,left),sch)['macro_accuracy'],reg,t,left,restart))
        _,reg,t,left,restart=max(opts,key=lambda x:(x[0],x[1],not x[3],-x[4]));t,info=fit_local(tri,R,D,'product',reg,seed,initial=t,maxiter=300);T=tensor(t,R,D,'product')
        # Frozen selection replay only; no new choices from held.
        prior=panel['arms'][primary];left=prior['selected_left']
        if reg!=prior['reg']or abs(prob_metrics(cal,prob_prediction(cal,T,left),sch)['macro_accuracy']-prior['cal']['macro_accuracy'])>1e-12:raise AssertionError('frozen selected product changed')
        hard={(a,b):frozenset((int(np.argmax(T[a,b])),))for a,b in known if int(np.argmax(T[a,b]))in known[a,b]}
        exact_rules=sum(int(np.argmax(T[a,b]))==c for a,b,c in trip)
        allhard={(a,b):frozenset((int(np.argmax(T[a,b])),))for a in range(R)for b in range(R)}
        result=dict(seed=seed,primary=primary,fit_rules=len(trip),local_argmax_correct=exact_rules,supported_rules=len(hard),true_prob_mean=float(np.mean([T[a,b,c]for a,b,c in trip])),true_prob_min=float(np.min([T[a,b,c]for a,b,c in trip])),
          hard_supported={s:pattern_metrics(z,set_prediction(z,hard),sch)for s,z in [('short',short),('long',long)]},
          unrestricted_hard={s:pattern_metrics(z,set_prediction(z,allhard),sch)for s,z in [('short',short),('long',long)]})
        rec.append(result);out.write_text(json.dumps(dict(pins=PINS,panels=rec),separators=(',',':'),allow_nan=False))
        print(seed,exact_rules,len(trip),result['hard_supported']['long']['macro_strict_correct'],flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--clutrr',type=Path,required=True);a.add_argument('--result',type=Path,required=True);a.add_argument('--out',type=Path,required=True);p=a.parse_args();run(p.clutrr,p.result,p.out)
