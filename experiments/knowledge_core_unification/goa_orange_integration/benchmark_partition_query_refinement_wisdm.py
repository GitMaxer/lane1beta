"""G144 frozen local model, source-blind actual query prefix refinement."""
import argparse,json,time
from pathlib import Path
import numpy as np
from .benchmark_wisdm_phase_residual import filehash,weight,standard,endpoint_hash
from .partition_local_metric import PartitionLocalMetric
from .partition_query_refinement import refine_partition_query,replay_query_refinement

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
            width=2.;lo=np.nextafter(np.floor(x/width)*width,-np.inf);hi=np.nextafter(np.floor(x/width)*width+width,np.inf)
            assert np.all(lo<=x)and np.all(x<=hi)
            for cap in (12,24,48):
                for policy in ('uniform','linear','sensitivity'):
                    t=time.perf_counter();v=refine_partition_query(model,y,lo,hi,x,budget_bits=cap,policy=policy,round_width=4);elapsed=(time.perf_counter()-t)*1000
                    assert replay_query_refinement(lo,hi,v.records)==(v.lower,v.upper) and v.logical_bits<=cap and len(v.records)==v.logical_bits
                    assert winner in v.possible
                    if v.winner is not None:assert v.winner==winner and all(scores[winner]<scores[j]for j in range(n)if j!=winner)
                    rows.append(dict(actor=int(actor),query=int(q),cap=cap,policy=policy,n=n,actual_pair=winner==true,cert=v.winner is not None,
                        possible=len(v.possible),logical_bits=v.logical_bits,record_bytes=len(v.records),rounds=v.rounds,bound_evals=v.bound_evaluations,
                        reference_checks=v.reference_checks,width=float(np.mean(np.asarray(v.upper)-v.lower)),ms=elapsed))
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
