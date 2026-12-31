"""Actual signed-state nested-chart checked read at fixed tolerance."""
import argparse,json,time,statistics
from pathlib import Path
import numpy as np
from ..y268.audit import decode
from ..y280.receipts import paired
from ..y297.chart import directions
from ..y303.row import RowProjector
from .ladder import Ladder,nested

def run(d):
    rows,checks=paired(d);c=d['capture'];seed=c['seed'];assert not checks['refused']
    W=decode(c['encoder']).astype(float);pairs={}
    for r in c['rows']:pairs.setdefault((r['split'],r['source'],r['gains'][1]),{})[r['sign']]=r
    for v in rows:
        a,b=pairs[v['split'],v['source'],v['gain']][-1],pairs[v['split'],v['source'],v['gain']][1]
        idx=np.array(v['event_ticks'])-1
        v['raw']=(decode(b['raw'])[idx].astype(float)-decode(a['raw'])[idx].astype(float))/2
    fit=[r for r in rows if r['split']=='fit'];names=list(dict.fromkeys(r['source'] for r in fit));base=[r for r in fit if r['source'] in names[:4]];new=[r for r in fit if r['source'] in names[4:]]
    early=np.vstack([r['raw'][:3] for r in base]);late=np.vstack([r['raw'][3:] for r in new]);U=directions(early,2);V=directions(late,2,U);Q=np.column_stack([U,V])
    bases=nested(Q,np.vstack([early,late]));p=Ladder(bases,W);fixed=RowProjector(bases[-1],W);x=np.vstack([r['raw'] for r in rows]);direct=x@W
    atol=2e-6;start=time.perf_counter();q=p.prepare(x,atol);prep=time.perf_counter()-start;start=time.perf_counter();f=fixed.prepare(x);fixed_prep=time.perf_counter()-start
    y=p.read(q);err=float(np.max(abs(y-direct)));native=np.vstack([v["z"] for v in rows]);native_delta=float(np.max(abs(y-native)));assert err<=atol
    z,s=fixed.read(f,atol);assert np.max(abs(z-direct))<=atol
    np.testing.assert_array_equal(q.base,x@U)
    for a,b in zip(bases,bases[1:]):np.testing.assert_array_equal(a,b[:,:a.shape[1]])
    times={k:[] for k in ('dense','ladder','fixed_highest')}
    for rep in range(100):
        for mode in ('dense','ladder','fixed_highest') if rep%2==0 else ('fixed_highest','ladder','dense'):
            start=time.perf_counter();v=x@W if mode=='dense' else p.read(q) if mode=='ladder' else fixed.read(f,atol)[0];times[mode].append(time.perf_counter()-start)
    counts={str(int(k)):int((q.rank==k).sum()) for k in np.unique(q.rank)}
    sizes=q.x.nbytes+q.rank.nbytes+q.bound.nbytes+q.base.nbytes+sum(len(v)*4+c.nbytes for _,v,c in q.groups)+4*len(q.fallback)
    return dict(seed=seed,checks=checks,ranks=[a.shape[1] for a in bases],rank_counts=counts,total_rows=len(x),certified_rows=int((q.rank>0).sum()),fallback=len(q.fallback),max_error=err,max_recorded_native_delta=native_delta,highest_fixed_certified=int(s.sum()),highest_fixed_error=float(np.max(abs(z-direct))),base_coords=q.base.size,ladder_numeric_bytes=sizes,fixed_numeric_bytes=f.x.nbytes+f.c.nbytes+f.bound.nbytes,input_bytes=x.nbytes,prepare_seconds=[prep,fixed_prep],median_seconds={k:statistics.median(v) for k,v in times.items()},physical_coordinate_checks=direct.size)
def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    res=[run(json.loads(v.read_text())) for v in a.paths];a.out.write_text(json.dumps(res,indent=2,sort_keys=True,allow_nan=False)+'\n')
    for r in res:print(r)
if __name__=='__main__':main()
