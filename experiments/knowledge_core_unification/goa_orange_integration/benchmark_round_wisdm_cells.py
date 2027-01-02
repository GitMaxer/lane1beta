"""Actual observed view simplex task geometry, compact round comparison."""
import argparse,json,time,statistics
from pathlib import Path
import numpy as np
from ..goa_orange.cross_space import _SIMPLEX
from .benchmark_wisdm_phase_residual import filehash,weight,standard,endpoint_hash
from .benchmark_contrastive_wisdm import select_model
from .benchmark_progressive_wisdm_cells import simplex_encode
from .directed_score_bounds import PreparedDirectedScore
from .fast_directed_score_bounds import fast_bounds
from .triangular_facet_geometry import triangular_envelope
from .triangular_facet_wire import encode_triangle_wire
from .round_progressive_directed import round_progressive_read,replay_rounds

def run(root,meta):
    path=root/meta['source_file'];assert filehash(path)==meta['source_sha']
    with np.load(path,allow_pickle=False)as f:S={k:f[k]for k in f.files}
    for k in ('fit','sel','held'):
        assert all(pin==endpoint_hash(u,a,meta['source'],z)for pin,u,a,z in zip(S[k+'_pins'],S[k+'_g'],S[k+'_a'],S[k+'_x']))
    sets=[set(S[k+'_g'])for k in ('fit','sel','held')];assert all(not sets[i]&sets[j]for i in range(3)for j in range(i))
    def target(k):
        p=root/meta[k+'_target'];assert filehash(p)==meta[k+'_sha']
        with np.load(p,allow_pickle=False)as f:
            assert np.array_equal(f['ids'],S[k+'_ids']);y=f['y'];assert all(pin==endpoint_hash(u,a,meta['target'],v)for pin,u,a,v in zip(f['pins'],S[k+'_g'],S[k+'_a'],y,strict=True));return y
    g,sg=S['fit_g'],S['sel_g'];w=weight(g);rm,rs=standard(S['fit_x'],w);Ty=target('fit');tm,ts=standard(Ty,w)
    Xp={k:simplex_encode((S[k+'_x']-rm)/rs)for k in ('fit','sel','held')}
    Yp={'fit':simplex_encode((Ty-tm)/ts),'sel':simplex_encode((target('sel')-tm)/ts)}
    d=Xp['fit'].shape[1];D=2*d
    X0={k:(p@_SIMPLEX).reshape(len(p),D)for k,p in Xp.items()};Y0={k:(p@_SIMPLEX).reshape(len(p),D)for k,p in Yp.items()}
    xm,xs=standard(X0['fit'],w);ym,ys=standard(Y0['fit'],w);X={k:(v-xm)/xs for k,v in X0.items()};Y={k:(v-ym)/ys for k,v in Y0.items()}
    m,fn,sel,fit_ms=select_model(X['fit'],Y['fit'],g,X['sel'],Y['sel'],sg,'cross_full',meta['source'],meta['target'])
    Yp['held']=simplex_encode((target('held')-tm)/ts);Y['held']=((Yp['held']@_SIMPLEX).reshape(len(Yp['held']),D)-ym)/ys
    known=np.isin(S['held_a'],meta['known']);actors=S['held_g'];rows=[]
    for actor in sorted(set(actors[known]))[:2]:
        ids=np.flatnonzero((actors==actor)&known)
        for q in ids[:3]:
            ref=int(np.flatnonzero(ids==q)[0]);prepared=PreparedDirectedScore(m,X['held'][q],ym,ys);direct_ms=[]
            for _ in range(5):
                t=time.perf_counter();dist=fn(X['held'][q:q+1],Y['held'][ids])[0];direct_ms.append((time.perf_counter()-t)*1000)
            winner=int(np.argmin(dist));p=Yp['held'][ids];N=len(ids)
            for cap in (4,8):
                t=time.perf_counter();cells=tuple(triangular_envelope(z,np.full(d,cap,dtype=int),engine='vectorized')for z in p);v=fast_bounds(prepared,cells);ms=(time.perf_counter()-t)*1000
                a=int(np.argmin(v.upper));possible=tuple(i for i,l in enumerate(v.lower)if l<=v.upper[a]);cert=len(possible)==1
                assert all(l<=z<=h for l,z,h in zip(v.lower,dist,v.upper))and(not cert or a==winner)
                common=dict(actor=int(actor),query_index=int(q),candidates=N,cap=cap,exact_numeric_winner_correct_pair=winner==ref,direct_numeric_ms=statistics.median(direct_ms))
                rows.append(dict(common,policy='fixed_bulk',round_width=0,certified=cert,correct_actual_pair=cert and a==ref,possible=len(possible),logical_bits=sum(v.logical_bits),
                                 record_bytes=0,cell_wire_bytes=sum(len(encode_triangle_wire(c))for c in cells),rounds=1,evaluations=N,elapsed_ms=ms))
                for policy,width in [('adaptive',4),('adaptive',8),('adaptive',16),('adaptive',32),('fixed_query',16)]:
                    t=time.perf_counter();v=round_progressive_read(prepared,p,budget_bits=2*N*d*cap,policy=policy,round_width=width,max_depth=12);ms=(time.perf_counter()-t)*1000
                    assert all(l<=z<=h for l,z,h in zip(v.lower,dist,v.upper))and(v.winner is None or v.winner==winner)
                    dd,cc,rr=replay_rounds(v.round_wire,N,d,max_depth=12)
                    assert np.array_equal(dd,v.depths)and np.array_equal(cc,v.codes)and rr==v.rounds
                    rows.append(dict(common,policy=policy,round_width=width,certified=v.winner is not None,correct_actual_pair=v.winner==ref,possible=len(v.possible),
                        logical_bits=v.logical_bits,record_bytes=len(v.round_wire),cell_wire_bytes=v.final_wire_bytes,rounds=v.rounds,evaluations=v.evaluations,elapsed_ms=ms))
    return dict(seed=meta['seed'],source=meta['source'],rows=rows,selection_mrr=sel,model_bytes=m.model_bytes,fit_ms=fit_ms)
def main():
    a=argparse.ArgumentParser();a.add_argument('--shards',type=Path,required=True);p=a.parse_args();manifest=json.loads((p.shards/'manifest.json').read_text());rows=[]
    for m in manifest['cases']:
        rows.append(run(p.shards,m));print(m['seed'],m['source'],file=__import__('sys').stderr,flush=True)
    print(json.dumps(dict(manifest=manifest,rows=rows),indent=2,allow_nan=False))
if __name__=='__main__':main()
