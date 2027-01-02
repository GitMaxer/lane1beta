"""Fresh actual simplex-encoded sensor views; same prefix box vs local triangle proof."""
import argparse,json,time
from pathlib import Path
import numpy as np
from ..goa_orange.cross_space import _SIMPLEX
from .benchmark_wisdm_phase_residual import prepare,filehash,weight,standard,endpoint_hash
from .benchmark_contrastive_wisdm import select_mrr,REGS
from .benchmark_progressive_wisdm_cells import simplex_encode
from .partition_local_metric import fit_partition_metric
from .query_conditioned_metric import paired_inventory
from .triangular_facet_geometry import triangular_envelope
from .triangular_facet_wire import encode_triangle_wire
from .partition_triangle_bounds import partition_triangle_bounds,_prepare,_vertices
from .partition_joint_bounds import bound_partition_joint
SEEDS=(27901,27903,27907,27909,27911,27913)

def run(root,meta):
    path=root/meta['source_file'];assert filehash(path)==meta['source_sha']
    with np.load(path,allow_pickle=False)as f:S={k:f[k]for k in f.files}
    for k in ('fit','sel','cal','held'):
        assert all(pin==endpoint_hash(u,a,meta['source'],x)for pin,u,a,x in zip(S[k+'_pins'],S[k+'_g'],S[k+'_a'],S[k+'_x']))
    sets=[set(S[k+'_g'])for k in ('fit','sel','cal','held')];assert all(not sets[i]&sets[j]for i in range(4)for j in range(i))
    def target(k):
        p=root/meta[k+'_target'];assert filehash(p)==meta[k+'_sha']
        with np.load(p,allow_pickle=False)as f:
            assert np.array_equal(f['ids'],S[k+'_ids']);y=f['y'];assert all(pin==endpoint_hash(u,a,meta['target'],v)for pin,u,a,v in zip(f['pins'],S[k+'_g'],S[k+'_a'],y,strict=True));return y
    g,sg=S['fit_g'],S['sel_g'];w=weight(g);rm,rs=standard(S['fit_x'],w);Ty=target('fit');tm0,ts0=standard(Ty,w)
    Xp={k:simplex_encode((S[k+'_x']-rm)/rs)for k in ('fit','sel','held')}
    Yp={k:simplex_encode((target(k)-tm0)/ts0)for k in ('fit','sel')}
    d=Xp['fit'].shape[1];D=2*d
    X0={k:(p@_SIMPLEX).reshape(len(p),D)for k,p in Xp.items()};Y0={k:(p@_SIMPLEX).reshape(len(p),D)for k,p in Yp.items()}
    qm,qs=standard(X0['fit'],w);tm,ts=standard(Y0['fit'],w)
    X={k:(v-qm)/qs for k,v in X0.items()};Y={k:(v-tm)/ts for k,v in Y0.items()}
    source=meta['source'];target_view=meta['target'];t=time.perf_counter();prepared=paired_inventory(X['fit'],Y['fit'],g);opts=[]
    for reg in REGS:
        m=fit_partition_metric(X['fit'],Y['fit'],g,source_view=source,target_view=target_view,reg=reg,prepared=prepared,maxiter=256)
        fn=lambda x,y,m=m:m.score(x,y,source_view=source,target_view=target_view)
        opts.append((select_mrr(fn,X['sel'],Y['sel'],sg),reg,m,fn))
    sel,_,model,fn=max(opts,key=lambda z:(z[0],z[1]));train_ms=(time.perf_counter()-t)*1000
    Yp['held']=simplex_encode((target('held')-tm0)/ts0);Y['held']=((Yp['held']@_SIMPLEX).reshape(len(Yp['held']),D)-tm)/ts
    known=np.isin(S['held_a'],meta['known']);actors=S['held_g'];rows=[]
    for actor in sorted(set(actors[known]))[:2]:
        ids=np.flatnonzero((actors==actor)&known);y=Y['held'][ids];p=Yp['held'][ids];n=len(y)
        for q in ids[:3]:
            x=X['held'][q];scores=fn(x[None],y)[0];gaps=scores[:,None]-scores[None,:];winner=int(np.argmin(scores));true=int(np.flatnonzero(ids==q)[0])
            for depth in (0,2,4,8):
                qc=triangular_envelope(Xp['held'][q],np.full(d,depth,dtype=int),engine='vectorized')
                tc=tuple(triangular_envelope(z,np.full(d,depth,dtype=int),engine='vectorized')for z in p)
                t0=time.perf_counter()
                try:
                    _,_,_,ql,qh=_vertices((qc,),qm,qs,_prepare(np.ones(D),qm,qs));_,_,_,tl,th=_vertices(tc,tm,ts,_prepare(np.ones(D),tm,ts))
                    axis=bound_partition_joint(model,ql[0],qh[0],tl,th);ams=(time.perf_counter()-t0)*1000
                    t0=time.perf_counter();b=partition_triangle_bounds(model,qc,tc,qm,qs,tm,ts);bms=(time.perf_counter()-t0)*1000
                except ValueError as exc:
                    if str(exc) not in ('bounded finite query and candidate target boxes','bounded finite logit box and coefficient inventory'):raise
                    rows.append(dict(actor=int(actor),query=int(q),depth=depth,n=n,refused=True,reason=str(exc)));continue
                assert np.all(scores>=b.triangle_lower)and np.all(scores<=b.triangle_upper)and np.all(gaps>=b.triangle_pair_lower)and np.all(gaps<=b.triangle_pair_upper)
                assert winner in b.triangle_pair_possible and winner in b.axis_pair_possible
                for win0 in (b.axis_pair_winner,b.axis_score_winner,b.triangle_pair_winner,b.triangle_score_winner):
                    if win0 is not None:assert win0==winner and all(scores[winner]<scores[j]for j in range(n)if j!=winner)
                assert b.axis_pair_winner==axis.pair_winner and b.axis_pair_possible==axis.pair_possible
                pw=np.asarray(b.triangle_pair_upper)-np.asarray(b.triangle_pair_lower);mask=~np.eye(n,dtype=bool)
                rows.append(dict(actor=int(actor),query=int(q),depth=depth,n=n,refused=False,actual_pair=winner==true,
                    axis_pair_cert=b.axis_pair_winner is not None,axis_score_cert=b.axis_score_winner is not None,
                    triangle_pair_cert=b.triangle_pair_winner is not None,triangle_score_cert=b.triangle_score_winner is not None,
                    axis_possible=len(b.axis_pair_possible),triangle_possible=len(b.triangle_pair_possible),axis_pair_width=b.axis_pair_width,triangle_pair_width=float(pw[mask].mean()),
                    bits=b.logical_bits,wire_bytes=len(encode_triangle_wire(qc))+sum(len(encode_triangle_wire(z))for z in tc),axis_ms=ams,combined_ms=bms,reference_checks=b.reference_checks))
    return dict(seed=meta['seed'],source=source,sel_mrr=sel,converged=model.converged,fit_coefficients=model.coefficients,model_bytes=model.model_bytes,train_ms=train_ms,rows=rows)

def main():
    a=argparse.ArgumentParser();a.add_argument('--cache',type=Path);a.add_argument('--shards',type=Path,required=True);a.add_argument('--seed',type=int,choices=SEEDS);p=a.parse_args()
    if p.cache:prepare(p.cache,p.shards,seeds=SEEDS)
    if p.seed is None:return
    manifest=json.loads((p.shards/'manifest.json').read_text());rows=[]
    for meta in manifest['cases']:
        if meta['seed']!=p.seed:continue
        rows.append(run(p.shards,meta));print(meta['seed'],meta['source'],file=__import__('sys').stderr,flush=True)
    print(json.dumps(dict(manifest=manifest,rows=rows),indent=2,allow_nan=False))
if __name__=='__main__':main()
