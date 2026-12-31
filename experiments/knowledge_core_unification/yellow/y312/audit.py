"""Audit weight-only physical replay against original actual primary receipt."""
import argparse,json
from pathlib import Path
import numpy as np
from ..y295.native import unpack,ARMS,QUERIES
from ..y250.readout import metrics

def audit(original,receipt):
    c=original['capture'];m=c['manifest'];r=receipt['capture'];assert r['seed']==m['seed'] and r['source_owner']==m['owner'] and r['physical_ticks']==672 and r['training_ticks']==0 and r['initial_bitwise'] and r['rollback_exact']
    B=unpack(c['decoder']['B']);bias=unpack(c['decoder']['b']);truth=m['truth'];groups=m['groups'];expected=[(s,j,template.format(s)) for part in ('old','new') for s in groups[part] for j,template in enumerate(QUERIES)]
    init={(v['source'],v['query_index']):v for v in c['initial']};n=0;miss=0
    def score(rr,initial=False):
        nonlocal n,miss
        assert [(v['source'],v['query_index'],v['cue']) for v in rr]==expected
        values={}
        for v in rr:
            s,j=v['source'],v['query_index'];q=init[s,j];assert v['ids']==q['ids'] and v['input']==q['input']
            z=unpack(v['raw']);w=np.asarray(v['winners']);assert z.shape==(4,128) and w.shape==(4,) and np.all((w>=0)&(w<=128))
            first=np.flatnonzero(w>0);first=int(first[0]) if len(first) else None;assert first==v['first'];miss+=int(first is None and j>0)
            if initial:assert v['raw']==q['raw'] and v['winners']==q['winners']
            f=z[first].astype(float) if first is not None else np.zeros(128);p=f@B+bias;np.testing.assert_allclose(p,v['prediction'],rtol=0.,atol=1e-10);n+=p.size
            if j:values.setdefault(s,[]).append((truth[s]['target'],p))
        result={}
        for k in ('old','new'):
            a,b=zip(*(z for s in groups[k] for z in values[s]));result[k]=metrics(np.asarray(a),np.asarray(b))
        return result
    initial=score(r['initial'],True);out={}
    for arm in ARMS:
        out[arm]={}
        for phase in ('old','new'):
            v=r['arms'][arm][phase];assert v['weights']==c['arms'][arm][phase]['weights']
            out[arm][phase]=score(v['read'])
    def v(arm,phase,k):return out[arm][phase][k]['mse']
    def improve(arm,phase,k):
        score0=v(arm,phase,k);return score0<=.99*min(initial[k]['mse'],v('shuffled',phase,k),v('no_update',phase,k))
    old=v('aligned','old','old');end=v('aligned','new','old')
    gates=dict(physical=miss==0,old=improve('aligned','old','old'),new=improve('aligned','new','new'),retention=end<=old+1e-8 and end<=min(v('shuffled','new','old'),v('no_update','new','old')))
    return dict(seed=r['seed'],physical_ticks=672,training_ticks=0,qualified=all(gates.values()),gates=gates,initial=initial,arms=out,missing_held=miss,independent_prediction_coords=n)
def main():
    p=argparse.ArgumentParser();p.add_argument('primary',type=Path);p.add_argument('receipt',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    res=audit(json.loads(a.primary.read_text()),json.loads(a.receipt.read_text()));print(res['seed'],res['gates']);a.out.write_text(json.dumps(res,indent=2,sort_keys=True,allow_nan=False)+'\n')
if __name__=='__main__':main()
