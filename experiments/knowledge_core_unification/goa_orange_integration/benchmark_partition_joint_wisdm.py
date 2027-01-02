"""G145 partial query and target boxes; same actual frozen G142 model."""
import argparse,json,time
from pathlib import Path
import numpy as np
from .benchmark_wisdm_phase_residual import filehash,weight,standard,endpoint_hash
from .partition_local_metric import PartitionLocalMetric
from .partition_joint_bounds import bound_partition_joint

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
            def box(v,width):
                return (v.copy(),v.copy())if not width else(np.nextafter(np.floor(v/width)*width,-np.inf),np.nextafter(np.floor(v/width)*width+width,np.inf))
            for qwidth,twidth in ((0.,0.),(.25,.25),(.5,.5),(1.,1.),(2.,2.),(.5,0.),(0.,.5),(2.,0.),(0.,2.)):
                lo,hi=box(x,qwidth);yl,yh=box(y,twidth);assert np.all(lo<=x)and np.all(x<=hi)and np.all(yl<=y)and np.all(y<=yh)
                t=time.perf_counter();b=bound_partition_joint(model,lo,hi,yl,yh);elapsed=(time.perf_counter()-t)*1000
                for l,h,w0 in ((b.independent_lower,b.independent_upper,b.independent_winner),(b.ratio_lower,b.ratio_upper,b.ratio_winner)):
                    assert np.all(np.asarray(l)<=scores)and np.all(scores<=np.asarray(h))
                    if w0 is not None:assert w0==winner and all(scores[w0]<scores[j]for j in range(n)if j!=w0)
                assert np.all(gaps>=np.asarray(b.pair_lower))and np.all(gaps<=np.asarray(b.pair_upper))and winner in b.pair_possible
                if b.pair_winner is not None:assert b.pair_winner==winner and all(scores[winner]<scores[j]for j in range(n)if j!=winner)
                iw=np.asarray(b.independent_upper)-b.independent_lower;rw=np.asarray(b.ratio_upper)-b.ratio_lower;pw=np.asarray(b.pair_upper)-b.pair_lower;mask=~np.eye(n,dtype=bool)
                rows.append(dict(actor=int(actor),query=int(q),qwidth=qwidth,twidth=twidth,n=n,actual_pair=winner==true,
                    independent_cert=b.independent_winner is not None,ratio_cert=b.ratio_winner is not None,pair_cert=b.pair_winner is not None,pair_possible=len(b.pair_possible),
                    independent_width=float(iw.mean()),ratio_width=float(rw.mean()),independent_pair_width=float((rw[:,None]+rw[None,:])[mask].mean()),pair_width=float(pw[mask].mean()),
                    total_ms=elapsed,reference_checks=b.reference_checks))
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
