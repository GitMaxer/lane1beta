"""Fixed actual native archive comparison, no held feedback."""
import argparse,json
from pathlib import Path
import numpy as np
from ..y295.native import unpack
from ..y332.geometry import feature,old_span
from ..y334.secant import step
from ..y250.readout import metrics
from ..y360.monotone import update

def evaluate_arm(doc,arm):
    c=doc['capture'];m=c['manifest'];seed=m['seed'];ac=c['arms'][arm];groups=m['groups']
    labels={s:np.asarray(m['truth'][s]['target']) for s in m['subjects']}
    def x(r):
        if r['first'] is None:return None
        z=r['rows'][r['first']];assert z['current_events']>0
        return feature(unpack(z['lanes']['basal']),'centered')
    def summarise(rows):
        if not rows:return dict(count=0,mse=None)
        a,b=zip(*rows);return dict(count=len(rows),**metrics(np.asarray(a),np.asarray(b)))
    M=np.zeros((256,32));N=M.copy();history=[];targets=[];scores={};stats=dict(repaired=0,fallback=0,old_improved=0,new_gain=0.,old_increase=0.,dose_increase=0.,source_updates=0,reference_total_frobenius=0.,candidate_total_frobenius=0.)
    def read(rows,swapped=False):
        vals={k:{g:[] for g in groups} for k in ('reference','candidate')};lex={k:[] for k in vals}
        for r in rows:
            a=x(r)
            if a is None:continue
            s=r['address_source'] if swapped else r['source'];g='old' if s in groups['old'] else 'new'
            for k,op in (('reference',M),('candidate',N)):
                p=a@op;vals[k][g].append((labels[s],p));lex[k].append((labels[r['source']],p))
        return {k:{**{g:summarise(v) for g,v in vv.items()},'all':summarise(vv['old']+vv['new']),'lexical':summarise(lex[k])} for k,vv in vals.items()}
    for part in ('old','new'):
        ph=ac['phases'][part]
        for r in ph['training']:
            a=x(r)
            if a is None:continue
            t=labels[r['source']];oldM=M;oldN=N;M,_=step(M,a,t,old_span(history,256),2)
            N,v=update(N,a,t,history,targets);stats['reference_total_frobenius']+=float(np.linalg.norm(M-oldM));stats['candidate_total_frobenius']+=float(np.linalg.norm(N-oldN));history.append(a);targets.append(t);stats['source_updates']+=1
            for k in ('repaired','fallback','old_improved','new_gain'):stats[k]+=v[k]
            for k in ('old_increase','dose_increase'):stats[k]=max(stats[k],v[k])
        np.testing.assert_array_equal(M,unpack(ph['operators']['basal_all2']))
        scores[part]=read(ph['read'])
    swap=read(ac['swap'],True);r=scores['new']['reference'];n=scores['new']['candidate']
    gates=dict(physical=all(v['count']==32 for v in (r['old'],r['new'],n['old'],n['new'])) and (arm=='static' or swap['candidate']['all']['count']==64),
        old_error=stats['old_increase']<=1e-10,dose=stats['dose_increase']<=1e-10,
        held_old=n['old']['mse']<=r['old']['mse']+1e-12,
        held_new=n['new']['mse']<.95*r['new']['mse'],
        presence=all(n[g]['mask_balanced_accuracy']>=r[g]['mask_balanced_accuracy'] for g in groups),
        swap=arm=='static' or swap['candidate']['all']['mse']<=swap['reference']['all']['mse']+1e-12)
    return dict(seed=seed,arm=arm,new_physical_ticks=0,stats=stats,scores=scores,swap=swap,gates=gates,qualified=all(gates.values()))

def evaluate(doc):
    return {arm:evaluate_arm(doc,arm) for arm in ('static','minimax')}
def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    res=[evaluate(json.loads(f.read_text())) for f in a.paths]
    for v in res:
        print([(r['seed'],arm,r['gates'],r['stats'],[(k,r['scores']['new'][k]['old']['mse'],r['scores']['new'][k]['new']['mse']) for k in ('reference','candidate')]) for arm,r in v.items()])
    a.out.write_text(json.dumps(res,indent=2,sort_keys=True,allow_nan=False)+'\n')
if __name__=='__main__':main()
