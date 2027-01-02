"""G146 joint source/target local reading on actual frozen G142 model."""
import argparse,json,time
from pathlib import Path
import numpy as np
from .benchmark_wisdm_phase_residual import filehash,weight,standard,endpoint_hash
from .contrastive_orientation import ContrastiveOrientation
from .directed_vertex_bounds import certify_vertices
from .directed_joint_refinement import refine_directed_joint,replay_joint_prefix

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
    model=ContrastiveOrientation("cross_full",meta['source'],meta['target'],D,tuple(m['parameters']),m['reg'],m['steps'],m['converged'])
    known=np.isin(S['held_a'],meta['known']);actors=S['held_g'];rows=[]
    for actor in sorted(set(actors[known]))[:2]:
        ids=np.flatnonzero((actors==actor)&known);y=Y[ids];n=len(y)
        for q in ids[:3]:
            x=X[q];scores=model.score(x[None],y,source_view=meta['source'],target_view=meta['target'])[0];winner=int(np.argmin(scores));true=int(np.flatnonzero(ids==q)[0]);gaps=scores[:,None]-scores[None,:]
            def box(v,width):
                return (v.copy(),v.copy())if not width else(np.nextafter(np.floor(v/width)*width,-np.inf),np.nextafter(np.floor(v/width)*width+width,np.inf))
            lo,hi=box(x,2.);yl,yh=box(y,2.);assert np.all(lo<=x)and np.all(x<=hi)and np.all(yl<=y)and np.all(y<=yh)
            for cap in (128,256,512):
                for policy in ('uniform','linear','pivot_linear'):
                    t=time.perf_counter();v=refine_directed_joint(model,lo,hi,yl,yh,x,y,budget_bits=cap,policy=policy,round_width=8);elapsed=(time.perf_counter()-t)*1000
                    assert replay_joint_prefix(lo,hi,yl,yh,v.records)==(v.query_lower,v.query_upper,v.target_lower,v.target_upper)
                    assert v.logical_bits<=cap and len(v.records)==2*v.logical_bits and winner in v.possible
                    if v.winner is not None:assert v.winner==winner and all(scores[winner]<scores[j]for j in range(n)if j!=winner)
                    t=time.perf_counter();z=certify_vertices(model,v.query_lower,v.query_upper,v.target_lower,v.target_upper);vm=(time.perf_counter()-t)*1000
                    assert winner in z.possible and set(z.possible)<=set(v.possible)
                    if z.winner is not None:assert z.winner==winner and all(scores[winner]<scores[j]for j in range(n)if j!=winner)
                    rows.append(dict(vertex_cert=z.winner is not None,vertex_possible=len(z.possible),vertex_count=z.vertices,vertex_checked=z.checked_vertices,vertex_peak=z.peak_working_array_bytes,vertex_ms=vm,actor=int(actor),query=int(q),cap=cap,policy=policy,n=n,actual_pair=winner==true,cert=v.winner is not None,
                        possible=len(v.possible),logical_bits=v.logical_bits,query_bits=v.query_bits,target_bits=v.target_bits,record_bytes=len(v.records),
                        rounds=v.rounds,bound_evals=v.bound_evaluations,reference_checks=v.reference_checks,ms=elapsed))
    return dict(seed=meta['seed'],source=meta['source'],rows=rows)
def main():
    a=argparse.ArgumentParser();a.add_argument('--shards',type=Path,required=True);a.add_argument('--models',type=Path,required=True);p=a.parse_args()
    manifest=json.loads((p.shards/'manifest.json').read_text());m=json.loads(p.models.read_text());assert manifest==m['manifest']
    pins={(z['seed'],z['source']):next(v['info']for v in z['rows']if v['arm']=='full_directed'and v['scope']=='mixed'and v['policy']=='rank')for z in m['rows']}
    rows=[]
    for meta in manifest['cases']:
        rows.append(run(p.shards,meta,pins[(meta['seed'],meta['source'])]));print(meta['seed'],meta['source'],file=__import__('sys').stderr,flush=True)
    print(json.dumps(dict(manifest=manifest,rows=rows,model_file_sha=filehash(p.models)),indent=2,allow_nan=False))
if __name__=='__main__':main()
