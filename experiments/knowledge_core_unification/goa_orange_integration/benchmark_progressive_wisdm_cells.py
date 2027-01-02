"""Actual observed view descriptors in explicit simplex coordinates; local read."""
import argparse,json,struct,time,statistics
from pathlib import Path
import numpy as np
from ..goa_orange.cross_space import _SIMPLEX
from .benchmark_wisdm_phase_residual import filehash,weight,standard,ridge,LAMS,endpoint_hash
from .benchmark_wisdm_candidate_set import score
from .benchmark_contrastive_wisdm import select_model,select_mrr,inventories
from .contrastive_orientation import fit_contrastive
from .directed_score_bounds import PreparedDirectedScore
from .fast_directed_score_bounds import fast_bounds
from .progressive_directed_cells import progressive_directed_read
from .triangular_facet_geometry import TriangleEnvelope
from .triangular_facet_wire import encode_triangle_wire

def simplex_encode(x):
    a=np.asarray(x);z=np.clip(a.reshape(len(a),-1,2),-12.,12.)
    logits=np.concatenate((z,np.zeros((*z.shape[:-1],1))),axis=-1);v=np.exp(logits-logits.max(-1,keepdims=True))
    return v/v.sum(-1,keepdims=True)

def score_metrics(rows):
    ranks=[]
    for z in rows:
        a=np.array(z.distances);r=z.candidates.index(z.observed);ranks.append(int((a<=a[r]).sum()))
    return dict(rows=len(ranks),top1=sum(r==1 for r in ranks),mrr=float(np.mean(1./np.asarray(ranks))))

def intermediate(prepared,trace,n,d,cap):
    records=trace[:(cap//2)*5];depth=np.zeros((n,d),int);codes=depth.copy()
    for i,j,k,c in struct.iter_unpack('!HBBB',records):
        assert k==depth[i,j]+1;depth[i,j]=k;codes[i,j]=codes[i,j]*4+c
    cells=tuple(TriangleEnvelope(tuple(map(int,depth[i])),tuple(map(int,codes[i])),engine='vectorized')for i in range(n));b=fast_bounds(prepared,cells)
    lo,hi=np.asarray(b.lower),np.asarray(b.upper);i=int(np.argmin(hi));p=np.flatnonzero(lo<=hi[i])
    return dict(winner=i if len(p)==1 else None,possible=len(p),logical_bits=2*len(records)//5,wire_bytes=sum(len(encode_triangle_wire(c))for c in cells),record_bytes=len(records))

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
    g,sg=S['fit_g'],S['sel_g'];w=weight(g);rm,rs=standard(S['fit_x'],w);Ty=target('fit');tm,ts=standard(Ty,w)
    Xp={k:simplex_encode((S[k+'_x']-rm)/rs)for k in ('fit','sel','held')}
    Yp={'fit':simplex_encode((Ty-tm)/ts),'sel':simplex_encode((target('sel')-tm)/ts)}
    D=Xp['fit'].shape[1]*2;D0=Xp['fit'].shape[1]
    X0={k:(p@_SIMPLEX).reshape(len(p),D)for k,p in Xp.items()};Y0={k:(p@_SIMPLEX).reshape(len(p),D)for k,p in Yp.items()}
    xm,xs=standard(X0['fit'],w);ym,ys=standard(Y0['fit'],w)
    X={k:(v-xm)/xs for k,v in X0.items()};Y={k:(v-ym)/ys for k,v in Y0.items()}
    m,fn,sel,fit_ms=select_model(X['fit'],Y['fit'],g,X['sel'],Y['sel'],sg,'cross_full',meta['source'],meta['target'])
    opts=[]
    for lam in LAMS:
        W,mx,my=ridge(X['fit'],Y['fit'],g,lam);b=my-mx@W;af=lambda x,y,W=W,b=b:score('raw',x@W+b,y);opts.append((select_mrr(af,X['sel'],Y['sel'],sg),lam,af))
    _,lam,affine=max(opts,key=lambda x:(x[0],x[1]))
    # No held target vectors or matching label used during model fitting.
    Yp['held']=simplex_encode((target('held')-tm)/ts);Y['held']=((Yp['held']@_SIMPLEX).reshape(len(Yp['held']),D)-ym)/ys
    known=np.isin(S['held_a'],meta['known']);actors=S['held_g'];arms={}
    for name,f in (('task_cross',fn),('raw_affine',affine),('raw_identity',lambda x,y:score('raw',x,y))):
        rows,ms,N,digest=inventories(f,X['held'],Y['held'],actors,known,known,meta['seed'],'known')
        arms[name]=dict(metrics=score_metrics(rows),score_ms=ms,comparisons=N,score_sha=digest)
    progressive=[]
    for actor in sorted(set(actors[known]))[:2]:
        ids=np.flatnonzero((actors==actor)&known)
        for q in ids[:3]:
            # Explicit actor inventory and observed target values; rank algorithm
            # sees only producer-revealed prefixes, exact numeric score reference separate.
            ref=int(np.flatnonzero(ids==q)[0]);prepared=PreparedDirectedScore(m,X['held'][q],ym,ys)
            direct_ms=[]
            for _ in range(5):
                t=time.perf_counter();dist=fn(X['held'][q:q+1],Y['held'][ids])[0];direct_ms.append((time.perf_counter()-t)*1000)
            winner=int(np.argmin(dist));p=Yp['held'][ids]
            for mode in ('adaptive','fixed_uniform','fixed_query'):
                maxbits=2*len(ids)*D0*8;t=time.perf_counter();r=progressive_directed_read(prepared,p,budget_bits=maxbits,policy=mode,max_depth=12);ms=(time.perf_counter()-t)*1000
                assert all(l<=v<=h for l,v,h in zip(r.lower,dist,r.upper))and(r.winner is None or r.winner==winner)
                for cap in (4,8):
                    rr=intermediate(prepared,r.refinement_records,len(ids),D0,2*len(ids)*D0*cap)
                    assert rr['winner'] is None or rr['winner']==winner
                    progressive.append(dict(actor=int(actor),query_index=int(q),candidates=len(ids),cap=cap,policy=mode,certified=rr['winner']is not None,possible=rr['possible'],
                       correct_actual_pair=rr['winner']==ref if rr['winner']is not None else False,exact_numeric_winner_correct_pair=winner==ref,
                       logical_bits=rr['logical_bits'],final_wire_bytes=rr['wire_bytes'],refinement_records_bytes=rr['record_bytes'],elapsed_full_cap_ms=ms,
                       direct_numeric_score_ms=statistics.median(direct_ms)))
    return dict(seed=meta['seed'],source=meta['source'],fit_ms=fit_ms,model_bytes=m.model_bytes,converged=m.converged,selection_mrr=sel,arms=arms,progressive=progressive)

def main():
    a=argparse.ArgumentParser();a.add_argument('--shards',type=Path,required=True);p=a.parse_args();manifest=json.loads((p.shards/'manifest.json').read_text());rows=[]
    for m in manifest['cases']:
        rows.append(run(p.shards,m));print(m['seed'],m['source'],file=__import__('sys').stderr,flush=True)
    print(json.dumps(dict(manifest=manifest,rows=rows),indent=2,allow_nan=False))
if __name__=='__main__':main()
