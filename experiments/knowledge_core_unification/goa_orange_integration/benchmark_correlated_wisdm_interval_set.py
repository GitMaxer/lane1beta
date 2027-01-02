"""Actual observed directed-score boxes: independent vs exact correlated gaps."""
import argparse,json,time,statistics
from pathlib import Path
from hashlib import sha256
import numpy as np
from ..goa_orange.cross_space import _SIMPLEX
from .benchmark_wisdm_phase_residual import filehash,weight,standard,endpoint_hash
from .benchmark_contrastive_wisdm import select_model,inventories
from .benchmark_progressive_wisdm_cells import simplex_encode
from .candidate_set_calibration import fit_candidate_set,apply_candidate_set
from .directed_score_bounds import PreparedDirectedScore
from .fast_directed_score_bounds import fast_bounds
from .triangular_facet_geometry import triangular_envelope
from .interval_candidate_set import lift_candidate_set
from .correlated_interval_set import correlated_gap_bounds,lift_correlated_candidate_set

def measured(fn):
    t=time.perf_counter();v=fn();return v,(time.perf_counter()-t)*1000

def run(root,meta):
    path=root/meta['source_file'];assert filehash(path)==meta['source_sha']
    with np.load(path,allow_pickle=False)as f:S={k:f[k]for k in f.files}
    for k in ('fit','sel','cal','held'):
        assert all(pin==endpoint_hash(u,a,meta['source'],z)for pin,u,a,z in zip(S[k+'_pins'],S[k+'_g'],S[k+'_a'],S[k+'_x']))
    sets=[set(S[k+'_g'])for k in ('fit','sel','cal','held')];assert all(not sets[i]&sets[j]for i in range(4)for j in range(i))
    def target(k):
        p=root/meta[k+'_target'];assert filehash(p)==meta[k+'_sha']
        with np.load(p,allow_pickle=False)as f:
            assert np.array_equal(f['ids'],S[k+'_ids']);y=f['y'];assert all(pin==endpoint_hash(u,a,meta['target'],v)for pin,u,a,v in zip(f['pins'],S[k+'_g'],S[k+'_a'],y,strict=True));return y
    g,sg=S['fit_g'],S['sel_g'];w=weight(g);rm,rs=standard(S['fit_x'],w);Ty=target('fit');tm,ts=standard(Ty,w)
    Xp={k:simplex_encode((S[k+'_x']-rm)/rs)for k in ('fit','sel','cal','held')}
    Yp={'fit':simplex_encode((Ty-tm)/ts),'sel':simplex_encode((target('sel')-tm)/ts)}
    d=Xp['fit'].shape[1];D=2*d
    X0={k:(p@_SIMPLEX).reshape(len(p),D)for k,p in Xp.items()};Y0={k:(p@_SIMPLEX).reshape(len(p),D)for k,p in Yp.items()}
    xm,xs=standard(X0['fit'],w);ym,ys=standard(Y0['fit'],w);X={k:(v-xm)/xs for k,v in X0.items()};Y={k:(v-ym)/ys for k,v in Y0.items()}
    m,fn,_,_=select_model(X['fit'],Y['fit'],g,X['sel'],Y['sel'],sg,'cross_full',meta['source'],meta['target'])
    for k in ('cal','held'):
        Yp[k]=simplex_encode((target(k)-tm)/ts);Y[k]=((Yp[k]@_SIMPLEX).reshape(len(Yp[k]),D)-ym)/ys
    known=np.isin(S['held_a'],meta['known']);actors=S['held_g'];rows=[]
    C,*_=inventories(fn,X['cal'],Y['cal'],S['cal_g'],np.ones(len(Y['cal']),bool),np.ones(len(Y['cal']),bool),meta['seed'],'cal')
    cal={mode:fit_candidate_set(C,mode=mode)for mode in ('gap','normalized_gap')}
    for actor in sorted(set(actors[known]))[:2]:
        ids=np.flatnonzero((actors==actor)&known)
        for q in ids[:3]:
            ref=int(np.flatnonzero(ids==q)[0]);prepared=PreparedDirectedScore(m,X['held'][q],ym,ys);dist=tuple(map(float,fn(X['held'][q:q+1],Y['held'][ids])[0]));p=Yp['held'][ids];N=len(ids)
            names=tuple(sha256(f'{meta["seed"]}:{actor}:{i}'.encode()).hexdigest()for i in range(N));truth=names[ref]
            for depth in (0,2,4,8,12):
                cells=tuple(triangular_envelope(z,np.full(d,depth,dtype=int),engine='vectorized')for z in p);v=fast_bounds(prepared,cells)
                for mode,proof in cal.items():
                    exact=apply_candidate_set(proof,candidates=names,distances=dist).candidates
                    base,base_ms=measured(lambda:lift_candidate_set(proof,candidates=names,lower=v.lower,upper=v.upper))
                    refset,ref_ms=measured(lambda:lift_correlated_candidate_set(proof,candidates=names,lower=v.lower,upper=v.upper))
                    sweep,sw_ms=measured(lambda:lift_correlated_candidate_set(proof,candidates=names,lower=v.lower,upper=v.upper,engine='sweep'))
                    assert refset==sweep and set(sweep.guaranteed_numeric_inclusion)<=set(exact)<=set(sweep.possible)
                    bounds=correlated_gap_bounds(v.lower,v.upper,mode,engine='sweep');delta=np.asarray(dist)-min(dist)
                    if mode=='normalized_gap':delta=delta/max(float(delta.mean()),1e-12)
                    assert all(l<=z<=h for (l,h),z in zip(bounds,delta))
                    rows.append(dict(actor=int(actor),query_index=int(q),mode=mode,depth=depth,candidates=N,exact_size=len(exact),exact_actual_pair_covered=truth in exact,
                        baseline_converged=base.exact_numeric_set,correlated_converged=sweep.exact_numeric_set,baseline_possible=len(base.possible),baseline_guaranteed=len(base.guaranteed_numeric_inclusion),
                        correlated_possible=len(sweep.possible),correlated_guaranteed=len(sweep.guaranteed_numeric_inclusion),baseline_ms=base_ms,reference_ms=ref_ms,sweep_ms=sw_ms))
    return dict(seed=meta['seed'],source=meta['source'],rows=rows)

def main():
    a=argparse.ArgumentParser();a.add_argument('--shards',type=Path,required=True);p=a.parse_args();manifest=json.loads((p.shards/'manifest.json').read_text());rows=[]
    for m in manifest['cases']:
        rows.append(run(p.shards,m));print(m['seed'],m['source'],file=__import__('sys').stderr,flush=True)
    micro=[];rng=np.random.default_rng(27841)
    for n in (2,4,8,16,32):
        for i in range(6):
            l=tuple(rng.uniform(-2,3,n));u=tuple(np.array(l)+rng.uniform(0,2,n))
            a,t=measured(lambda:correlated_gap_bounds(l,u,'normalized_gap',engine='reference'))
            b,t2=measured(lambda:correlated_gap_bounds(l,u,'normalized_gap',engine='sweep'));assert a==b
            micro.append(dict(candidates=n,reference_ms=t,sweep_ms=t2))
    print(json.dumps(dict(manifest=manifest,rows=rows,micro=micro),indent=2,allow_nan=False))
if __name__=='__main__':main()
