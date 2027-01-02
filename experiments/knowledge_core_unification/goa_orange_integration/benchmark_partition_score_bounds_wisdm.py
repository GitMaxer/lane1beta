"""Frozen actual G142 partition models; partial source coordinate uncertainty."""
import argparse,json,time
from pathlib import Path
import numpy as np
from .benchmark_wisdm_phase_residual import filehash,weight,standard,endpoint_hash
from .partition_local_metric import PartitionLocalMetric
from .partition_score_bounds import bound_partition_scores,ratio_bounds_fast,gatebox_bounds

def run(root,meta,pinned):
    path=root/meta['source_file'];assert filehash(path)==meta['source_sha']
    with np.load(path,allow_pickle=False)as f:S={k:f[k]for k in f.files}
    for k in ('fit','held'):
        assert all(pin==endpoint_hash(u,a,meta['source'],x)for pin,u,a,x in zip(S[k+'_pins'],S[k+'_g'],S[k+'_a'],S[k+'_x']))
    sets=[set(S[k+'_g'])for k in ('fit','sel','cal','held')];assert all(not sets[i]&sets[j]for i in range(4)for j in range(i))
    def target(k):
        p=root/meta[k+'_target'];assert filehash(p)==meta[k+'_sha']
        with np.load(p,allow_pickle=False)as f:
            assert np.array_equal(f['ids'],S[k+'_ids']);y=f['y'];assert all(pin==endpoint_hash(u,a,meta['target'],v)for pin,u,a,v in zip(f['pins'],S[k+'_g'],S[k+'_a'],y,strict=True));return y
    w=weight(S['fit_g']);xm,xs=standard(S['fit_x'],w);ym,ys=standard(target('fit'),w)
    X=(S['held_x']-xm)/xs;Y=(target('held')-ym)/ys;D=X.shape[1];m=pinned
    model=PartitionLocalMetric(meta['source'],meta['target'],D,tuple(m['parameters']),m['reg'],m['steps'],m['converged'])
    known=np.isin(S['held_a'],meta['known']);actors=S['held_g'];rows=[]
    for actor in sorted(set(actors[known]))[:2]:
        ids=np.flatnonzero((actors==actor)&known);y=Y[ids];n=len(y)
        for q in ids[:3]:
            x=X[q];scores=model.score(x[None],y,source_view=meta['source'],target_view=meta['target'])[0];winner=int(np.argmin(scores));true=int(np.flatnonzero(ids==q)[0]);gaps=scores[:,None]-scores[None,:]
            for width in (0.,.25,.5,1.,2.):
                lo=x.copy()if not width else np.nextafter(np.floor(x/width)*width,-np.inf)
                hi=x.copy()if not width else np.nextafter(np.floor(x/width)*width+width,np.inf)
                assert np.all(lo<=x)and np.all(x<=hi)
                t=time.perf_counter();b=bound_partition_scores(model,lo,hi,y);total=(time.perf_counter()-t)*1000
                for l,h,w0 in ((b.gatebox_lower,b.gatebox_upper,b.gatebox_winner),(b.ratio_lower,b.ratio_upper,b.ratio_winner)):
                    assert np.all(np.asarray(l)<=scores)and np.all(scores<=np.asarray(h))
                    if w0 is not None:assert w0==winner and all(scores[w0]<scores[j]for j in range(n)if j!=w0)
                assert np.all(gaps>=np.asarray(b.pair_lower))and np.all(gaps<=np.asarray(b.pair_upper))and winner in b.pair_possible
                if b.pair_winner is not None:assert b.pair_winner==winner and all(scores[winner]<scores[j]for j in range(n)if j!=winner)
                qv=np.asarray(model.coefficients);P=qv[D:].reshape(D,D);v=(y*y)@P.T
                L=np.r_[lo[:-1],0.];H=np.r_[hi[:-1],0.]
                t=time.perf_counter();gatebox_bounds(L,H,v);gate_ms=(time.perf_counter()-t)*1000
                t=time.perf_counter();ratio_bounds_fast(L,H,v);ratio_ms=(time.perf_counter()-t)*1000
                t=time.perf_counter();ratio_bounds_fast(L,H,(v[:,None,:]-v[None,:,:]).reshape(n*n,D));pair_ms=(time.perf_counter()-t)*1000
                gw=np.asarray(b.gatebox_upper)-b.gatebox_lower;rw=np.asarray(b.ratio_upper)-b.ratio_lower;pw=np.asarray(b.pair_upper)-b.pair_lower;mask=~np.eye(n,dtype=bool)
                rows.append(dict(actor=int(actor),query=int(q),width=width,n=n,actual_pair=winner==true,gatebox_cert=b.gatebox_winner is not None,ratio_cert=b.ratio_winner is not None,
                    pair_cert=b.pair_winner is not None,pair_possible=len(b.pair_possible),gate_width=float(gw.mean()),ratio_width=float(rw.mean()),
                    ratio_independent_pair_width=float((rw[:,None]+rw[None,:])[mask].mean()),pair_width=float(pw[mask].mean()),
                    gate_ms=gate_ms,ratio_ms=ratio_ms,pair_ms=pair_ms,total_ms=total,reference_checks=b.reference_checks))
    return dict(seed=meta['seed'],source=meta['source'],rows=rows)
def main():
    a=argparse.ArgumentParser();a.add_argument('--shards',type=Path,required=True);a.add_argument('--models',type=Path,required=True);p=a.parse_args()
    manifest=json.loads((p.shards/'manifest.json').read_text());m=json.loads(p.models.read_text());assert manifest==m['manifest']
    pins={(z['seed'],z['source']):next(v['info']for v in z['rows']if v['arm']=='partition'and v['scope']=='mixed'and v['policy']=='rank')for z in m['rows']}
    rows=[]
    for meta in manifest['cases']:
        rows.append(run(p.shards,meta,pins[(meta['seed'],meta['source'])]));print(meta['seed'],meta['source'],file=__import__('sys').stderr,flush=True)
    print(json.dumps(dict(manifest=manifest,rows=rows,model_file_sha=filehash(p.models)),indent=2,allow_nan=False))
if __name__=='__main__':main()
