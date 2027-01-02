"""Actual observed actor-separated calibrated finite-set source-cell reading."""
import argparse,json,time,statistics
from pathlib import Path
from hashlib import sha256
import numpy as np
from ..goa_orange.cross_space import _SIMPLEX
from .benchmark_wisdm_phase_residual import filehash,weight,standard,endpoint_hash
from .benchmark_contrastive_wisdm import select_model,inventories
from .benchmark_progressive_wisdm_cells import simplex_encode
from .benchmark_wisdm_candidate_set import assess
from .candidate_set_calibration import fit_candidate_set,apply_candidate_set
from .directed_score_bounds import PreparedDirectedScore
from .fast_directed_score_bounds import fast_bounds
from .triangular_facet_geometry import triangular_envelope
from .triangular_facet_wire import encode_triangle_wire
from .round_progressive_directed import round_progressive_read,replay_rounds
from .progressive_interval_set import progressive_calibrated_read
from .interval_candidate_set import lift_candidate_set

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
    m,fn,sel,fit_ms=select_model(X['fit'],Y['fit'],g,X['sel'],Y['sel'],sg,'cross_full',meta['source'],meta['target'])
    for k in ('cal','held'):
        Yp[k]=simplex_encode((target(k)-tm)/ts);Y[k]=((Yp[k]@_SIMPLEX).reshape(len(Yp[k]),D)-ym)/ys
    known=np.isin(S['held_a'],meta['known']);actors=S['held_g'];rows=[]
    C,*_=inventories(fn,X['cal'],Y['cal'],S['cal_g'],np.ones(len(Y['cal']),bool),np.ones(len(Y['cal']),bool),meta['seed'],'cal')
    H,*_=inventories(fn,X['held'],Y['held'],actors,known,known,meta['seed'],'held')
    exact_population={};cal={}
    for mode in ('rank','gap','normalized_gap'):
        p=fit_candidate_set(C,mode=mode);cal[mode]=p;exact_population[mode]=dict(metrics=assess(H,p),groups=len(p.groups),threshold=p.threshold)
    for actor in sorted(set(actors[known]))[:2]:
        ids=np.flatnonzero((actors==actor)&known)
        for q in ids[:3]:
            ref=int(np.flatnonzero(ids==q)[0]);prepared=PreparedDirectedScore(m,X['held'][q],ym,ys)
            dist=tuple(map(float,fn(X['held'][q:q+1],Y['held'][ids])[0]));p=Yp['held'][ids];N=len(ids)
            candidates=tuple(sha256(f'{meta["seed"]}:{actor}:{i}'.encode()).hexdigest()for i in range(N));truth=candidates[ref]
            for cap in (4,8):
                t=time.perf_counter();cells=tuple(triangular_envelope(z,np.full(d,cap,dtype=int),engine='vectorized')for z in p);v=fast_bounds(prepared,cells);bulk_ms=(time.perf_counter()-t)*1000
                t=time.perf_counter();top=round_progressive_read(prepared,p,budget_bits=2*N*d*cap,policy='adaptive',round_width=16,max_depth=12);top_ms=(time.perf_counter()-t)*1000
                for mode,proof in cal.items():
                    exact=apply_candidate_set(proof,candidates=candidates,distances=dist).candidates
                    common=dict(actor=int(actor),query_index=int(q),mode=mode,cap=cap,candidates=N,exact_size=len(exact),exact_actual_pair_covered=truth in exact)
                    def record(arm,z,logical,wire,records,ms):
                        assert set(z.guaranteed_numeric_inclusion)<=set(exact)<=set(z.possible)
                        if z.exact_numeric_set:assert z.possible==exact
                        rows.append(dict(common,policy=arm,converged=z.exact_numeric_set,nontrivial_converged=z.exact_numeric_set and len(exact)<N,possible=len(z.possible),guaranteed=len(z.guaranteed_numeric_inclusion),
                            logical_bits=logical,cell_wire_bytes=wire,record_bytes=records,elapsed_ms=ms))
                    t=time.perf_counter();z=lift_candidate_set(proof,candidates=candidates,lower=v.lower,upper=v.upper)
                    record('fixed_bulk',z,sum(v.logical_bits),sum(len(encode_triangle_wire(c))for c in cells),0,bulk_ms+(time.perf_counter()-t)*1000)
                    t=time.perf_counter();z=lift_candidate_set(proof,candidates=candidates,lower=top.lower,upper=top.upper)
                    record('top1_adaptive',z,top.logical_bits,top.final_wire_bytes,len(top.round_wire),top_ms+(time.perf_counter()-t)*1000)
                    for policy in ('adaptive','fixed_query'):
                        t=time.perf_counter();z=progressive_calibrated_read(prepared,proof,candidates=candidates,points=p,budget_bits=2*N*d*cap,policy=policy,round_width=16);ms=(time.perf_counter()-t)*1000
                        dd,cc,rr=replay_rounds(z.round_wire,N,d);assert np.array_equal(dd,z.depths)and np.array_equal(cc,z.codes)and rr==z.rounds
                        record(policy,z,z.logical_bits,z.final_wire_bytes,len(z.round_wire),ms)
    return dict(seed=meta['seed'],source=meta['source'],selection_mrr=sel,model_bytes=m.model_bytes,exact_population=exact_population,rows=rows)
def main():
    a=argparse.ArgumentParser();a.add_argument('--shards',type=Path,required=True);p=a.parse_args();manifest=json.loads((p.shards/'manifest.json').read_text());rows=[]
    for m in manifest['cases']:
        rows.append(run(p.shards,m));print(m['seed'],m['source'],file=__import__('sys').stderr,flush=True)
    print(json.dumps(dict(manifest=manifest,rows=rows),indent=2,allow_nan=False))
if __name__=='__main__':main()
