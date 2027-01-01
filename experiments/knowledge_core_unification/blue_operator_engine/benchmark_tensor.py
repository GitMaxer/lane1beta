"""Reproducible detached arithmetic, noise/role, streaming and CPU timing.
Run: python -m experiments.knowledge_core_unification.blue_operator_engine.benchmark_tensor
"""
from __future__ import annotations
import json
import lzma
import itertools
from pathlib import Path
from time import perf_counter_ns
import platform
import numpy as np
from .tensor_sketch import BlockCircular, TensorSketch, StreamingTensorSketch, TensorProductSketch

def unit(x):
    return x/max(np.linalg.norm(x),1e-12)

def sparse(rng,n,k):
    x=np.zeros(n); i=rng.choice(n,k,replace=False); x[i]=rng.normal(size=k)
    return unit(x)

def median_us(x):
    return float(np.median(x)/1000)

def elapsed(fn):
    t=perf_counter_ns(); fn(); return perf_counter_ns()-t

def timing(seed):
    rng=np.random.default_rng(seed)
    rows=[]
    # C-like pair dimensions and expanded HKB width; large widths illustrate
    # crossover, not a claim that the current organism uses them.
    for p,q,m in ((24,24,32),(24,16,64),(64,64,256),(64,64,512),(256,256,512),(256,256,1024)):
        op=TensorSketch.create(p,q,m,seed+97*p+31*q+m)
        for k in sorted(set(min(p,q,k) for k in (0,1,2,4,8,16,24,32,64,128,256))):
            a=sparse(rng,p,k);b=sparse(rng,q,k)
            refs={mode:op.receipt(a,b,mode) for mode in ('event','dense','fft','outer')}
            times={mode:[] for mode in ('event','dense','fft')}
            for i in range(41):
                for mode in rng.permutation(list(times)):
                    mode=str(mode)
                    t=elapsed(lambda:op.bind(a,b,mode))
                    if i>4: times[mode].append(t)
            r=refs['event'];ref=refs['outer'].value
            rows.append(dict(p=p,q=q,width=m,k=k,left_sketch_nnz=r.left_sketch_nnz,right_sketch_nnz=r.right_sketch_nnz,
                event_products=r.products,dense_products=refs['dense'].products,outer_products=refs['outer'].products,
                hash_terms=r.hash_terms,hash_bytes=r.hash_bytes,
                scratch_lower_bytes={mode:rr.dense_scratch_bytes_lower_bound for mode,rr in refs.items()},
                max_abs_error={mode:float(np.max(np.abs(rr.value-ref))) for mode,rr in refs.items()},
                allclose={mode:bool(np.allclose(rr.value,ref,rtol=1e-12,atol=1e-12)) for mode,rr in refs.items()},
                latency_us={mode:median_us(t) for mode,t in times.items()},
                raw_latency_ns=times))
    return rows

def select_threshold(cal,width):
    # Fit one event/dense switch and adapt only from fit data: no use of held seeds.
    q=[r for r in cal if r['width']==width]
    thresholds=[-1]+sorted(set(r['event_products'] for r in q))
    return min(thresholds,key=lambda t:sum(r['latency_us']['event' if r['event_products']<=t else 'dense'] for r in q))

def noise(seed):
    rng=np.random.default_rng(seed)
    # Independent held tuples for kernel error / geometry separation.
    # No hidden target words supplied and no trained phenotype involved.
    cases=[]
    for p,q in ((24,16),(24,24),(64,64)):
        n=144; k=min(p,q)//2
        a=np.stack([sparse(rng,p,k) for _ in range(n)])
        b=np.stack([sparse(rng,q,k) for _ in range(n)])
        ix,jx=np.triu_indices(n,1)
        ideal=np.sum(a[ix]*a[jx],axis=1)*np.sum(b[ix]*b[jx],axis=1)
        swap=None
        if p==q:
            swap=(a,b)
        noiser_a=np.stack([unit(x+.4*unit(rng.normal(size=p))) for x in a])
        noiser_b=np.stack([unit(x+.4*unit(rng.normal(size=q))) for x in b])
        # Exact outer-product nearest cleanup using factorized kernel: no
        # materialized tensors necessary, and ideal baseline remains visible.
        target=np.arange(n)
        exact_score=(noiser_a@a.T)*(noiser_b@b.T)
        for m in (32,64,128,256,512):
            op=TensorSketch.create(p,q,m,seed+37*m+p*q)
            v=np.stack([op.bind(x,y,'event') for x,y in zip(a,b)])
            vv=np.stack([op.bind(x,y,'event') for x,y in zip(noiser_a,noiser_b)])
            g=v@v.T
            rough=g[ix,jx]
            # Similarity normalized only for cleanup, not kernel estimator.
            vn=np.stack([unit(x) for x in v]);vvn=np.stack([unit(x) for x in vv])
            pred=vvn@vn.T
            role=None
            if swap is not None:
                rev=np.stack([unit(op.bind(y,x)) for x,y in zip(a,b)])
                role=[float(np.mean(np.sum(rev*vn,axis=1))),int(np.count_nonzero(np.sum(rev*vn,axis=1)>.99))]
            err=rough-ideal
            cases.append(dict(p=p,q=q,m=m,n=n,pairs=len(ix),kernel_rmse=float(np.sqrt(np.mean(err*err))),
              kernel_bias=float(err.mean()),kernel_max_absolute_error=float(np.max(np.abs(err))),
              mean_sketch_squared_norm=float(np.mean(np.sum(v*v,axis=1))),
              exact_outer_cleanup=int(np.sum(np.argmax(exact_score,axis=1)==target)),
              approximate_cleanup=int(np.sum(np.argmax(pred,axis=1)==target)),
              clean_distinct=len(set(x.tobytes() for x in v)),cross_tuple_high_cos=int(np.sum((vn@vn.T)[ix,jx]>.99)),
              reversed_mean_cos=None if role is None else role[0],reversed_high_cos=None if role is None else role[1],
              hash_bytes=op.nbytes,output_bytes=8*m,
              kernel_samples=[dict(i=int(i),j=int(j),ideal=float(t),sketch=float(s)) for i,j,t,s in zip(ix[:12],jx[:12],ideal[:12],rough[:12])]))
    return cases

def stream(seed):
    rng=np.random.default_rng(seed)
    op=TensorSketch.create(24,16,64,seed+43)
    a=unit(rng.normal(size=24));b=unit(rng.normal(size=16));state=StreamingTensorSketch(op,a,b)
    events=[];max_error=0.
    for i in range(384):
        da=np.zeros(24);db=np.zeros(16)
        # One or two affected coordinates; includes single-sided update.
        da[rng.integers(24)]=rng.normal(scale=.02)
        if i%3==0: db[rng.integers(16)]=rng.normal(scale=.02)
        t=perf_counter_ns(); v,n=state.update(da,db);us=(perf_counter_ns()-t)/1000
        a+=da;b+=db
        t=perf_counter_ns(); fresh=op.receipt(a,b,'event'); fresh_us=(perf_counter_ns()-t)/1000
        error=float(np.max(np.abs(v-fresh.value)))
        max_error=max(max_error,error)
        events.append(dict(step=i,delta_products=n,full_event_products=fresh.products,max_abs_error=error,delta_us=us,full_us=fresh_us))
    pre=state.value
    p=state.rebase()
    return dict(seed=seed,retained_state_bytes=state.state_bytes,hash_bytes=op.nbytes,events=events,max_abs_error=max_error,
        rebase_error=float(np.max(np.abs(pre-p))),ref_exact_after_rebase=bool(np.array_equal(p,op.bind(a,b))))

def block(seed):
    rng=np.random.default_rng(seed)
    widths=[24,24,16]; out=[]
    for k in (1,2,4,8,16):
        for i in range(32):
            a=np.concatenate([sparse(rng,s,k) for s in widths]);b=np.concatenate([sparse(rng,s,k) for s in widths])
            ref=BlockCircular.bind(a,b,widths,'fft');v=BlockCircular.bind(a,b,widths,'event')
            d=BlockCircular.bind(a,b,widths,'dense')
            prod=3*k*k
            a2=a.copy();a2[:24]+=rng.normal(size=24)
            unchanged=np.array_equal(BlockCircular.bind(a2,b,widths,'event')[24:],v[24:])
            out.append(dict(k=k,event_products=prod,dense_products=sum(s*s for s in widths),
                event_error=float(np.max(np.abs(ref-v))),dense_error=float(np.max(np.abs(ref-d))),unrelated_blocks_exact=unchanged))
    return out

def multiway(seed):
    rng=np.random.default_rng(seed)
    dims=(24,24,16)
    rows=[]
    for width in (32,64,256,512):
        op=TensorProductSketch(dims,width,seed+width)
        for k in ((1,2,16),(16,2,1),(24,24,16),(4,16,2),(24,1,16),(8,8,8)):
            for sample in range(8):
                vs=[sparse(rng,d,ki) for d,ki in zip(dims,k)]
                ref=op.bind(vs,'outer')
                order_rows=[]
                for order in itertools.permutations(range(3)):
                    r=op.receipt(vs,'event',order)
                    f=op.bind(vs,'fft',order)
                    order_rows.append(dict(order=order,products=sum(r.stage_products),
                        event_max_error=float(np.max(np.abs(r.value-ref))),fft_max_error=float(np.max(np.abs(f-ref)))))
                sparse_r=op.receipt(vs,'event',order='sparse_first')
                cost_r=op.receipt(vs,'event',order='support_cost')
                order_times={name:[] for name in ('stock','sparse_first','support_cost')}
                for i in range(9):
                    for mode in rng.permutation(list(order_times)):
                        order=None if mode=='stock' else mode
                        t=elapsed(lambda:op.bind(vs,'event',order=order))
                        if i>1: order_times[mode].append(t)
                rows.append(dict(width=width,k=k,sample=sample,hash_bytes=op.nbytes,
                   sparse_products=sum(sparse_r.stage_products),stock_products=order_rows[0]['products'],
                   support_cost_products=sum(cost_r.stage_products),
                   oracle_min_products=min(r['products'] for r in order_rows),order_rows=order_rows,
                   sparse_max_error=float(np.max(np.abs(sparse_r.value-ref))),
                   cost_max_error=float(np.max(np.abs(cost_r.value-ref))),
                   order_latency_us={mode:median_us(t) for mode,t in order_times.items()}))
    return rows

def main():
    fit=[13103,13109,13121]
    held=[13127,13147,13151]
    fit_rows=[r for s in fit for r in timing(s)]
    held_rows=[r for s in held for r in timing(s)]
    widths=sorted(set(r['width'] for r in fit_rows))
    th={m:select_threshold(fit_rows,m) for m in widths}
    # negative threshold means never-event. Runtime threshold 0 still
    # executes zero-product event, generally faster than needless dense conv.
    for r in held_rows:
        r['fit_switch_threshold']=max(0,th[r['width']])
        r['fit_switch']='event' if r['event_products']<=r['fit_switch_threshold'] else 'dense'
        r['fastest_observed_backend']=min(r['latency_us'],key=r['latency_us'].get)
    report=dict(
        environment=dict(python=platform.python_version(),platform=platform.platform(),numpy=np.__version__,machine=platform.machine(),
          latency='interleaved per-query wall timings, 5 warmup iterations omitted; includes validation, allocations and receipt',
          accounting='products = mathematical products, not machine instructions; scratch lower bounds omit transient validation/support-index arrays; FFT complex bins not interpreted as real MACs'),
        fit_seeds=fit,held_seeds=held,thresholds=th,fit_timing=fit_rows,held_timing=held_rows,
        noise={s:noise(s) for s in held},streaming=[stream(s) for s in held],block={s:block(s) for s in held},multiway={s:multiway(s) for s in held+[13159,13163,13171]})
    path=Path(__file__).with_name('tensor_evidence.json.xz')
    path.write_bytes(lzma.compress(json.dumps(report,separators=(',',':'),allow_nan=False).encode(),preset=6))
    print(path, 'rows',len(fit_rows),len(held_rows),'thresholds',th)
    print('parity', sum(all(r['allclose'].values()) for r in fit_rows+held_rows),'/',len(fit_rows+held_rows),
          'max error',max(max(r['max_abs_error'].values()) for r in fit_rows+held_rows))
    print('stream max error', max(s['max_abs_error'] for s in report['streaming']))

if __name__=='__main__': main()
