"""Actual native VSA SDR -> HMT -> Blue C support/crossover audit.
No physical tick is invoked. Every calibration owner and token ID is
disjoint from every held owner and token ID; no semantic-performance claim.
"""
from __future__ import annotations
import argparse, json, lzma, platform
from hashlib import sha256
from pathlib import Path
from time import perf_counter_ns
import numpy as np
import torch
from ziwago.core.harmonic_microzones import compile_native_tokens
from ..blue_zone_activation.benchmark import make_core
from ..blue_zone_activation.geometry import Geometry,unit
from ..blue_zone_activation.fast import WalshGeometry
from .tensor_sketch import TensorSketch, CachedPairScatter

DIMS=(24,24,16)
FIT=(13201,13207,13211)
HELD=(13217,13219,13229)
WIDTHS=(32,64,256,512)
BACKENDS=('event','dense','fft')
PAIR_ROLES=((0,1),(0,2),(1,2))
BANK_SIZE=128
N_TRIPLES=48

def hash_a(a):
    return sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

def timed(fn):
    t=perf_counter_ns(); v=fn(); return v,perf_counter_ns()-t

def support(a):
    return dict(n=int(a.size),nnz=int(np.count_nonzero(a)),
        near_zero_1e_12=int(np.count_nonzero(np.abs(a)<=1e-12)),
        near_zero_1e_3=int(np.count_nonzero(np.abs(a)<=1e-3)))

def rows_for_seed(seed,ids,assets,thresholds=None,collect=True):
    rng=np.random.default_rng(seed+502)
    core=make_core(seed,assets)
    before=int(core.chemistry.tick)
    table=compile_native_tokens(core.vsa_encoder,tuple(map(int,ids)),dtype=np.float64)
    vectors=unit(table.flat)
    # Native owner is not used as a model for prediction or invoked to tick.
    clock_after=int(core.chemistry.tick)
    if before!=clock_after:
        raise RuntimeError('source extraction unexpectedly advanced physical clock')
    tuples=np.stack([rng.choice(BANK_SIZE,3,replace=False) for _ in range(N_TRIPLES)])
    cases=[]
    for mode,G in (('qr',Geometry),('walsh',WalshGeometry)):
        geo=G(seed+12150)
        ops={(i,j,w):TensorSketch.create(DIMS[i],DIMS[j],w,seed+1009*i+103*j+3*w) for i,j in PAIR_ROLES for w in WIDTHS}
        for t,k in enumerate(tuples):
            frame=geo.frame(vectors[k],'factorized')
            blocks=np.split(frame.h,[24,48])
            before_h=frame.digest
            for i,j in PAIR_ROLES:
                a,b=blocks[i],blocks[j]
                for w in WIDTHS:
                    op=ops[(i,j,w)]
                    ref=op.receipt(a,b,'outer')
                    r={mode:op.receipt(a,b,mode) for mode in BACKENDS}
                    times={mode:[] for mode in BACKENDS+('switch',) if mode!='switch' or thresholds is not None}
                    repeats=9
                    for repeat in range(repeats):
                        for backend in rng.permutation(list(times)):
                            backend=str(backend)
                            if backend=='switch':
                                out,ns=timed(lambda:op.receipt(a,b,'auto',thresholds[w]))
                            else:
                                out,ns=timed(lambda:op.receipt(a,b,backend))
                            if repeat>=2: times[backend].append(int(ns))
                    e=r['event']
                    chosen=e if thresholds is None else op.receipt(a,b,'auto',thresholds[w])
                    row=dict(geometry=mode,trial=t,frame_hash=before_h,left_role=i,right_role=j,width=w,
                        role_support_left=support(a),role_support_right=support(b),
                        left_count_nnz=e.left_sketch_nnz,right_count_nnz=e.right_sketch_nnz,
                        event_products=e.products,dense_products=r['dense'].products,outer_products=ref.products,hash_terms=e.hash_terms,
                        hash_bytes=e.hash_bytes,output_bytes=e.value.nbytes,
                        scratch_lower_bytes={k:v.dense_scratch_bytes_lower_bound for k,v in r.items()},
                        max_abs_error={k:float(np.max(np.abs(v.value-ref.value))) for k,v in r.items()},
                        allclose={k:bool(np.allclose(v.value,ref.value,atol=1e-12,rtol=1e-12)) for k,v in r.items()},
                        timing_us={k:float(np.median(v)/1000) for k,v in times.items()},
                        raw_timing_ns=times,selected_mode=None if thresholds is None else chosen.mode,
                        selected_parity=bool(np.allclose(chosen.value,ref.value,atol=1e-12,rtol=1e-12)))
                    cases.append(row)
            if frame.digest!=before_h: raise RuntimeError('C frame altered by sketch')
    after=int(core.chemistry.tick);core.close()
    if before!=after: raise RuntimeError('audit advanced physical clock')
    return dict(seed=seed,token_ids=ids.tolist(),tuples=tuples.tolist(),native_sdr_source_hash=hash_a(table.bins),
        native_sdr_unique=len({v.tobytes() for v in table.bins}),raw_sdr_active_per_token=40,raw_sdr_capacity_per_token=2048,
        hmt_support=[support(x) for x in vectors],clock_before=before,clock_after=after,physical_ticks=after-before,rows=cases)

def fit_thresholds(cal):
    rows=[r for s in cal for r in s['rows']]
    out={}
    for w in WIDTHS:
        v=[r for r in rows if r['width']==w]
        thresholds=sorted(set([0]+[r['event_products'] for r in v]))
        out[w]=min(thresholds,key=lambda t:sum(r['timing_us']['event' if r['event_products']<=t else 'dense'] for r in v))
    return out

def direct_comparison(assets):
    seeds=(13231,13237,13241,13247,13249,13259)
    backends=('event','dense','fft','direct','cached')
    sources=np.random.default_rng(13200).permutation(np.arange(32,50256))[BANK_SIZE*6:BANK_SIZE*12].reshape(-1,BANK_SIZE)
    results=[]
    for seed,ids in zip(seeds,sources):
        rng=np.random.default_rng(seed+502)
        core=make_core(seed,assets);clock=int(core.chemistry.tick)
        try:
            table=compile_native_tokens(core.vsa_encoder,tuple(map(int,ids)),dtype=np.float64)
            if int(core.chemistry.tick)!=clock: raise RuntimeError('source extraction advanced clock')
        finally:core.close()
        v=unit(table.flat)
        tuples=np.stack([rng.choice(BANK_SIZE,3,replace=False) for _ in range(24)])
        rows=[]
        for geometry,G in (('qr',Geometry),('walsh',WalshGeometry)):
            geo=G(seed+12150)
            ops={(i,j,w):TensorSketch.create(DIMS[i],DIMS[j],w,seed+1009*i+103*j+3*w) for i,j in PAIR_ROLES for w in WIDTHS}
            caches={k:CachedPairScatter(op) for k,op in ops.items()}
            for trial,k in enumerate(tuples):
                frame=geo.frame(v[k],'factorized');pin=frame.digest
                blocks=np.split(frame.h,[24,48])
                for i,j in PAIR_ROLES:
                    a,b=blocks[i],blocks[j]
                    for w in WIDTHS:
                        op=ops[(i,j,w)];cached=caches[(i,j,w)]
                        f=lambda backend:cached.bind(a,b) if backend=='cached' else op.bind_fast(a,b,backend)
                        ref=op.bind(a,b,'outer')
                        error={name:float(np.max(np.abs(f(name)-ref))) for name in backends}
                        times={name:[] for name in backends}
                        for rep in range(9):
                            for name in rng.permutation(list(times)):
                                name=str(name)
                                _,ns=timed(lambda:f(name))
                                if rep>=2: times[name].append(int(ns))
                        rows.append(dict(geometry=geometry,trial=trial,frame_hash=pin,left_role=i,right_role=j,width=w,
                            event_products=op.receipt(a,b,'event').products,direct_products=int(np.count_nonzero(a)*np.count_nonzero(b)),
                            cached_products=int(a.size*b.size),hash_bytes=op.nbytes,cached_additional_bytes=cached.additional_bytes,
                            max_abs_error=error,raw_timing_ns=times,timing_us={name:float(np.median(t)/1000) for name,t in times.items()}))
                if frame.digest!=pin:raise RuntimeError('frame altered')
        results.append(dict(seed=seed,token_ids=ids.tolist(),source_hash=hash_a(table.bins),tuples=tuples.tolist(),physical_ticks=0,rows=rows))
        print('direct',seed,flush=True)
    # Choose FIXED backend per width from independent fit data; compare with
    # every other fixed backend and cached-memory tradeoff on held.
    thresholds={}
    for w in WIDTHS:
        v=[r for s in results[:3] for r in s['rows'] if r['width']==w]
        thresholds[w]=min(backends[:-1],key=lambda name:sum(r['timing_us'][name] for r in v))
    return dict(fit=[s for s in results[:3]],held=[s for s in results[3:]],selected_fixed_backend=thresholds,
        physical_ticks=0,sources_disjoint=True,platform=platform.platform(),numpy=np.__version__,torch=torch.__version__,
        note='Same output contract: bind_fast or CachedPairScatter.bind, no receipt construction timed. Extra static pair-table bytes explicitly charged. Fresh token IDs disjoint from prior support audit.')

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--assets',type=Path,required=True)
    p.add_argument('--direct-audit',action='store_true')
    p.add_argument('--out',type=Path,default=Path(__file__).with_name('tensor_native_support.json.xz'))
    args=p.parse_args()
    if args.direct_audit:
        result=direct_comparison(args.assets)
        target=Path(__file__).with_name('tensor_native_direct.json.xz') if args.out==Path(__file__).with_name('tensor_native_support.json.xz') else args.out
        target.write_bytes(lzma.compress(json.dumps(result,separators=(',',':'),allow_nan=False).encode(),preset=6))
        print('selected',result['selected_fixed_backend'],flush=True)
        return
    # Disjoint BPE IDs between every owner, not simply new RNG on same words.
    bank=np.random.default_rng(13200).permutation(np.arange(32,50256))[:BANK_SIZE*(len(FIT)+len(HELD))].reshape(-1,BANK_SIZE)
    fit=[]
    for seed,ids in zip(FIT,bank[:len(FIT)]):
        fit.append(rows_for_seed(seed,ids,args.assets))
        print('fit',seed,flush=True)
    th=fit_thresholds(fit)
    held=[]
    for seed,ids in zip(HELD,bank[len(FIT):]):
        held.append(rows_for_seed(seed,ids,args.assets,th))
        print('held',seed,flush=True)
    result=dict(fit_seeds=FIT,held_seeds=HELD,fit=fit,held=held,thresholds=th,
        sources_disjoint=bool(len(np.unique(bank))==bank.size),physical_ticks=sum(s['physical_ticks'] for s in fit+held),
        torch=torch.__version__,numpy=np.__version__,platform=platform.platform(),
        note='Actual native source SDRs, detached C geometry/operator, no native physical runtime tick or knowledge training. Timing includes receipt and validation. Fit threshold minimizes sum of measured per-case medians; actual held switch timed separately. FP near-zero counts measured, no truncation.')
    args.out.write_bytes(lzma.compress(json.dumps(result,separators=(',',':'),allow_nan=False).encode(),preset=6))
    print('thresholds',th,'cases',sum(len(s['rows']) for s in fit+held),'ticks',result['physical_ticks'],flush=True)

if __name__=='__main__':main()
