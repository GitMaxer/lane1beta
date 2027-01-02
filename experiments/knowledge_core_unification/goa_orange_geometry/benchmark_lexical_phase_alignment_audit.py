"""Frozen GEO33 orientation vs same-h identity and reversed orientation.

Diagnostic only; no model/feature/bandwidth changes after HELD.
"""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
from .benchmark_lexical_relation_geometry import (WN_ARCHIVE,WN_NOUN,GROUPS,RELATIONS,load_archive,lexical,make_inventory,verify_disjoint,rank_stats)
from .benchmark_lexical_phase_rotor import inventory_table,pairs
from .lexical_phase_rotor import phase_bank,fpe,fit_complex,Operator,score_list
from .predictive_geometry_uncertainty import group_weights

def run(path,result):
    old=json.loads(result.read_text())
    if old['archive']!=WN_ARCHIVE or old['member']!=WN_NOUN:raise ValueError('pinned source')
    nodes,edges,_=load_archive(path);eligible=[(a,b,r)for a,b,r in edges if nodes[a].group==nodes[b].group and nodes[a].group in GROUPS];known=set(eligible)
    ids=sorted({x for a,b,r in eligible for x in (a,b)});features={i:lexical(nodes[i])for i in ids}
    rows=[]
    for seed in sorted(set(p['seed']for p in old['panels'])):
        order=np.random.default_rng(seed).permutation(GROUPS)
        for rel in RELATIONS:
            fit,cal,held=[make_inventory(nodes,eligible,features,gg,rel,seed,240)for gg in (order[:5],order[5:8],order[8:])]
            verify_disjoint(fit,cal,held);x,y,g=pairs(fit,known);hx,hq,hc,ids=inventory_table(held,features)
            for p in [p for p in old['panels']if p['seed']==seed and p['relation']==rel]:
                if [fit.sha,cal.sha,held.sha]!=[p['fit_source_sha'],p['cal_source_sha'],p['held_source_sha']]:raise AssertionError('exact inventory replay')
                selected=p['cal_rotor'];rec=p['rows'][selected];h,l=rec['h'],rec['lambda_'];omega=phase_bank(p['width'],seed)
                a,b=fpe(x,omega,h),fpe(y,omega,h);op=fit_complex(a,b,g,selected,l,seed+7919)
                if op.digest!=rec['operator_sha']:raise AssertionError('exact learned orientation replay')
                table=fpe(hx,omega,h);w=group_weights(held.groups);j=np.arange(len(hq))
                modes={'selected':op,'identity':Operator('fpe_identity',np.empty(0,complex),np.empty(0,complex)),
                       'reversed':Operator('rotor_inverse',np.conj(op.a),np.empty(0,complex))}
                out={}
                for name,o in modes.items():
                    s=score_list(o,table,table,hq,hc);p0=s[j,held.positives];alt=(s.sum(1)-p0)/31
                    fit_res=float(group_weights(g)@np.mean(abs(o.apply(a)-b)**2,axis=1))
                    out[name]=dict(mrr=rank_stats(s,held)['macro_mrr'],fit_direct_squared_chord=fit_res,held_direct_mean_cos=float(w@p0),
                      held_alternative_mean_cos=float(w@alt),held_direct_minus_alternatives=float(w@(p0-alt)))
                rows.append(dict(seed=seed,relation=rel,width=p['width'],h=h,selected=selected,mean_abs_rotation_rad=float(np.mean(abs(np.angle(op.a)))),modes=out))
    return rows

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--wordnet',type=Path,required=True);a.add_argument('--result',type=Path,required=True);a.add_argument('--out',type=Path,required=True);args=a.parse_args()
    args.out.write_text(json.dumps(run(args.wordnet,args.result),separators=(',',':'),allow_nan=False))
