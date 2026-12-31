"""Actual signed-state row-level bounded linear read benchmark."""
import argparse,json,time,statistics
from pathlib import Path
import numpy as np
from ..y268.audit import decode
from ..y280.receipts import paired
from ..y297.chart import directions
from ..y302.read import Projector
from .row import RowProjector
def run(d):
    rows,checks=paired(d);c=d['capture'];seed=c['seed'];assert not checks['refused']
    W=decode(c['encoder']).astype(float);pairs={}
    for r in c['rows']:pairs.setdefault((r['split'],r['source'],r['gains'][1]),{})[r['sign']]=r
    for v in rows:
        a,b=pairs[v['split'],v['source'],v['gain']][-1],pairs[v['split'],v['source'],v['gain']][1];idx=np.array(v['event_ticks'])-1
        v['raw']=(decode(b['raw'])[idx].astype(float)-decode(a['raw'])[idx].astype(float))/2
    fit=[r for r in rows if r['split']=='fit'];names=list(dict.fromkeys(r['source'] for r in fit));base=[r for r in fit if r['source'] in names[:4]];new=[r for r in fit if r['source'] in names[4:]]
    U=directions(np.vstack([r['raw'][:3] for r in base]),2);V=directions(np.vstack([r['raw'][3:] for r in new]),2,U);Q=np.column_stack([U,V])
    p=Projector(Q,W);b=RowProjector(Q,W);x=np.vstack([v['raw'] for v in rows]);direct=x@W
    start=time.perf_counter();z=p.prepare(x);p_time=time.perf_counter()-start;start=time.perf_counter();q=b.prepare(x);b_time=time.perf_counter()-start
    # Chunked max must reproduce original full-column envelope to numerical tolerance.
    np.testing.assert_allclose(q.bound,z.bound.max(1),rtol=1e-12,atol=1e-16)
    assert np.all(np.max(abs(q.c@b.T-direct),axis=1)<=q.bound)
    trials={}
    for tol in (2e-6,1e-5,1e-4):
        y,good=b.read(q,tol);err=float(np.max(abs(y-direct)));assert err<=tol
        times={k:[] for k in ('dense','row','column')}
        for rep in range(100):
            for mode in ('dense','row','column') if rep%2==0 else ('column','row','dense'):
                start=time.perf_counter();v=x@W if mode=='dense' else b.read(q,tol)[0] if mode=='row' else p.read(z,tol)[0];times[mode].append(time.perf_counter()-start)
        trials[str(tol)]=dict(total_rows=len(x),certified_rows=int(good.sum()),fallback_rows=int((~good).sum()),maximum_error=err,median_seconds={k:statistics.median(v) for k,v in times.items()})
    return dict(seed=seed,checks=checks,column_prepared_bytes=z.x.nbytes+z.c.nbytes+z.bound.nbytes,row_prepared_bytes=q.x.nbytes+q.c.nbytes+q.bound.nbytes,input_bytes=x.nbytes,prepare_seconds=[p_time,b_time],all_bounds_checked=direct.size,trials=trials)
def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    res=[run(json.loads(v.read_text())) for v in a.paths];a.out.write_text(json.dumps(res,indent=2,sort_keys=True,allow_nan=False)+'\n')
    for r in res:print(r['seed'],[(k,v['certified_rows'],v['maximum_error'],v['median_seconds']) for k,v in r['trials'].items()])
if __name__=='__main__':main()
