"""Actual signed-state physical linear read, certified approximation and exact fallback."""
import argparse,json,time,statistics
from pathlib import Path
import numpy as np
from ..y268.audit import decode
from ..y280.receipts import paired
from ..y297.chart import directions
from .read import Projector

def run(d):
    rows,checks=paired(d);c=d['capture'];seed=c['seed'];assert not checks['refused']
    W=decode(c['encoder']).astype(float);pairs={}
    for r in c['rows']:pairs.setdefault((r['split'],r['source'],r['gains'][1]),{})[r['sign']]=r
    for v in rows:
        a,b=pairs[v['split'],v['source'],v['gain']][-1],pairs[v['split'],v['source'],v['gain']][1]
        idx=np.array(v['event_ticks'])-1
        v['raw']=(decode(b['raw'])[idx].astype(float)-decode(a['raw'])[idx].astype(float))/2
    fit=[r for r in rows if r['split']=='fit'];names=list(dict.fromkeys(r['source'] for r in fit));base=[r for r in fit if r['source'] in names[:4]];new=[r for r in fit if r['source'] in names[4:]]
    U=directions(np.vstack([r['raw'][:3] for r in base]),2);V=directions(np.vstack([r['raw'][3:] for r in new]),2,U);Q=np.column_stack([U,V])
    p=Projector(Q,W);x=np.vstack([v['raw'] for v in rows]);direct=x@W
    native=np.vstack([v['z'] for v in rows]);physical_round=float(np.max(abs(direct-native)))
    np.testing.assert_allclose(direct,native,rtol=1e-5,atol=2e-6)
    t=time.perf_counter();z=p.prepare(x);prep=time.perf_counter()-t;unprotected=z.c@p.T
    assert np.all(abs(unprotected-direct)<=z.bound)
    exact,mask=p.read(z,0.);np.testing.assert_array_equal(exact,direct);assert not mask.any()
    trials={}
    for tol in (2e-6,1e-5,1e-4):
        y,safe=p.read(z,tol);error=abs(y-direct);assert np.max(error)<=tol
        timings={'dense':[],'certified':[]}
        for rep in range(40):
            for mode in ('dense','certified') if rep%2==0 else ('certified','dense'):
                start=time.perf_counter();v=x@W if mode=='dense' else p.read(z,tol)[0];timings[mode].append(time.perf_counter()-start)
        fractions={}
        for part in ('fit','val','gaincal','held'):
            select=np.repeat([r['split']==part for r in rows],4);fractions[part]=[(int(safe[select][j::4].sum()),int(safe[select][j::4].size)) for j in range(4)]
        d0=x.shape[1]*W.shape[1]*len(x)
        # Actual work for read: full projected rows, mixed, and selected exact columns.
        full=safe.all(1);none=~safe.any(1);mixed=~(full|none)
        approx_ops=int((full.sum()+mixed.sum())*Q.shape[1]*W.shape[1]);exact_ops=int(none.sum()*x.shape[1]*W.shape[1]+(~safe[mixed]).sum()*x.shape[1])
        trials[str(tol)]=dict(coordinates=direct.size,certified=int(safe.sum()),fallback=int((~safe).sum()),maximum_error=float(error.max()),full_rows=int(full.sum()),mixed_rows=int(mixed.sum()),fallback_rows=int(none.sum()),dense_dot_products=d0,approx_and_exact_dot_products=approx_ops+exact_ops,parts=fractions,median_seconds={k:statistics.median(v) for k,v in timings.items()})
    return dict(seed=seed,checks=checks,physical_projection_delta=physical_round,prep_seconds=prep,prepared_numeric_bytes=z.x.nbytes+z.c.nbytes+z.bound.nbytes,input_bytes=x.nbytes,all_bounds_checked=direct.size,max_unprotected_to_bound=float(np.max(abs(unprotected-direct)/np.maximum(z.bound,1e-300))),trials=trials)
def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    res=[run(json.loads(v.read_text())) for v in a.paths];a.out.write_text(json.dumps(res,indent=2,sort_keys=True,allow_nan=False)+'\n')
    for r in res:print(r['seed'],[(k,v['certified'],v['fallback'],v['maximum_error'],v['median_seconds']) for k,v in r['trials'].items()])
if __name__=='__main__':main()
