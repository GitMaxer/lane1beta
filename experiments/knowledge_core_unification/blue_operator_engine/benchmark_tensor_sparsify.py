"""Fresh actual SDR support audit for conservative transient sparsification.
No native physical ticks; no fact acquisition/semantic transfer claim."""
from __future__ import annotations
import argparse, itertools, json, lzma, platform
from pathlib import Path
from hashlib import sha256
from time import perf_counter_ns
import numpy as np
import torch
from ziwago.core.harmonic_microzones import compile_native_tokens
from ..blue_zone_activation.benchmark import make_core
from ..blue_zone_activation.geometry import Geometry,unit
from ..blue_zone_activation.fast import WalshGeometry
from .tensor_sketch import TensorSketch,CachedPairScatter
from .tensor_sparsify import TransientSparsifier

FIT=(13309,13313,13327);HELD=(13331,13337,13339)
DIMS=(24,24,16);WIDTHS=(32,64,256,512)
PAIRS=((0,1),(0,2),(1,2))
STRICT=.10
BANK=128
NOISE=(0.,.15,.4)
# User uncertainty is external to operator. Here low/moderate values are
# deliberately passed even at noisy queries; safety comes from error bound,
# not knowing the true perturbation. High-uncertainty guard audited separately.
UNCERTAINTY={0.:.05,.15:.15,.4:.20}

def digest(x):return sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def timed(fn):
    t=perf_counter_ns();out=fn();return out,perf_counter_ns()-t

def build_keys(rng,n=16):
    # All individual participants appear in known set; unseen pair
    # combinations are disjoint from known pairs, no semantic labels.
    known=list(zip(rng.permutation(n).tolist(),rng.permutation(n).tolist()))
    rem=[z for z in itertools.product(range(n),repeat=2) if z not in set(known)]
    ids=rng.choice(len(rem),size=32,replace=False)
    known.extend(rem[i] for i in ids[:16]);novel=[rem[i] for i in ids[16:]]
    return known+novel

def quality(d,a,b,exact,op,tol):
    err=float(np.linalg.norm(d.value-exact))
    eno=float(np.linalg.norm(exact))
    rel=err/eno if eno>0 else None
    if d.accepted:
        aa=np.where(d.left_mask,a,0.);bb=np.where(d.right_mask,b,0.)
        eo=float(np.linalg.norm(np.outer(a,b)-np.outer(aa,bb)))
        safe=err<=d.truncation_sketch_bound+1e-12 and eo<=d.truncation_outer_bound+1e-12
        if rel is not None: safe=safe and rel<=tol+1e-12
        actual_products=op.receipt(aa,bb,d.backend).products
    else:
        eo=0.
        safe=bool(np.allclose(d.value,exact,atol=1e-12,rtol=1e-12))
        actual_products=op.receipt(a,b,d.backend).products
    return dict(accepted=d.accepted,attempted=d.attempted,reason=d.reason,backend=d.backend,
        full_support=d.full_support,proposed_support=d.proposed_support,selected_support=d.selected_support,
        full_pairs=d.full_pairs,selected_pairs=d.realized_input_pairs,attempted_pairs=d.attempted_input_pairs,
        actual_backend_products=actual_products,outer_bound=d.truncation_outer_bound,sketch_bound=d.truncation_sketch_bound,
        relative_outer_bound=d.relative_outer_bound,relative_sketch_outer_bound=d.relative_sketch_outer_bound,
        relative_sketch_bound=d.relative_sketch_bound,actual_outer_error=eo,actual_sketch_error=err,actual_rel_sketch=rel,
        certified=safe,output_hash=digest(d.value),left_kept=np.flatnonzero(d.left_mask).tolist(),
        right_kept=np.flatnonzero(d.right_mask).tolist(),max_occupancy=d.max_bucket_occupancy)

def source(seed,ids,assets):
    core=make_core(seed,assets);clock=int(core.chemistry.tick)
    try:
        table=compile_native_tokens(core.vsa_encoder,tuple(map(int,ids)),dtype=np.float64)
        end=int(core.chemistry.tick)
        if end!=clock:raise RuntimeError('source extraction advanced clock')
    finally:core.close()
    v=unit(table.flat)
    return table,v,clock,end

def run_seed(seed,ids,assets):
    rng=np.random.default_rng(seed+81)
    table,v,clock,end=source(seed,ids,assets)
    # Disjoint role-specific ID pools with fixed size, same tuple plan for QR/Walsh.
    plans={}
    for i,j in PAIRS:
        keys=build_keys(rng)
        third=3-i-j
        triple=[]
        for a,b in keys:
            k=[0,0,0]
            k[i]=16*i+a;k[j]=16*j+b;k[third]=16*third+int(rng.integers(16))
            triple.append(k)
        plans[(i,j)]=(keys,triple)
    result=[]
    retrieval=[]
    for mode,G in (('qr',Geometry),('walsh',WalshGeometry)):
        geo=G(seed+12150)
        for i,j in PAIRS:
            keys,triples=plans[(i,j)]
            frames=[geo.frame(v[k],'factorized') for k in triples]
            blocks=[np.split(f.h,[24,48]) for f in frames]
            # Noise plan identical per width and sparse policy; fresh
            # geometry-specific direction (not optimized for mask).
            nr=np.random.default_rng(seed+1009*i+103*j)
            perturb=[(unit(nr.normal(size=DIMS[i])),unit(nr.normal(size=DIMS[j]))) for _ in keys]
            for w in WIDTHS:
                op=TensorSketch.create(DIMS[i],DIMS[j],w,seed+310+1009*i+103*j+3*w)
                cached=CachedPairScatter(op)
                policies={str(t):TransientSparsifier(op,t,t,.15,.25) for t in (.05,.10,.20)}
                event=TransientSparsifier(op,STRICT,STRICT,.15,.25,approximate_mode='event')
                # Exact codebook (all pair combinations) independent of any
                # approximate read. New tuples are never fed to a trainer.
                exact_clean=np.stack([op.bind_fast(k[i],k[j],'direct') for k in blocks])
                codebook=np.stack([unit(x) for x in exact_clean])
                approx_clean=[]
                for eps in NOISE:
                    for case,(key,k,pin_obj,nz) in enumerate(zip(keys,blocks,frames,perturb)):
                        a0,b0=k[i],k[j];pin=pin_obj.digest
                        a=a0+eps*np.linalg.norm(a0)*nz[0];b=b0+eps*np.linalg.norm(b0)*nz[1]
                        input_pin=(digest(a),digest(b))
                        exact=op.bind_fast(a,b,'direct')
                        d=policies['0.1'].bind(a,b,UNCERTAINTY[eps])
                        row=dict(geometry=mode,left_role=i,right_role=j,width=w,case=case,pair_key=key,
                           stratum='known' if case<32 else 'novel',noise=eps,uncertainty=UNCERTAINTY[eps],
                           source_frame_hash=pin,input_hash=input_pin,strict=quality(d,a,b,exact,op,STRICT),
                           cached_bytes=cached.additional_bytes,operator_bytes=op.nbytes)
                        if eps==0.:
                            approx_clean.append(d.value)
                            for t in (.05,.20):
                                r=policies[str(t)].bind(a,b,UNCERTAINTY[eps])
                                row[str(t)]=quality(r,a,b,exact,op,t)
                            fixed=policies['0.1'].bind(a,b,UNCERTAINTY[eps],fixed_fraction=.75)
                            row['fixed75']=quality(fixed,a,b,exact,op,STRICT)
                            e=event.bind(a,b,UNCERTAINTY[eps])
                            row['event']=quality(e,a,b,exact,op,STRICT)
                            row['event_direct_abs_diff']=float(np.max(np.abs(e.value-d.value)))
                            u=policies['0.1'].bind(a,b,.8)
                            row['uncertain_guard']=quality(u,a,b,exact,op,STRICT)
                        # Timing including sparse selection and receipt. Use
                        # subset every 4th pair to keep CPU work bounded; case
                        # index is independent of observed performance.
                        if case%4==0:
                            times={x:[] for x in ('candidate','event_candidate','dense','direct','cached')}
                            fns={
                                'candidate':lambda:policies['0.1'].bind(a,b,UNCERTAINTY[eps]),
                                'event_candidate':lambda:event.bind(a,b,UNCERTAINTY[eps]),
                                'dense':lambda:op.bind_fast(a,b,'dense'),
                                'direct':lambda:op.bind_fast(a,b,'direct'),
                                'cached':lambda:cached.bind(a,b)}
                            for rep in range(7):
                                for name in rng.permutation(list(times)):
                                    name=str(name)
                                    _,ns=timed(fns[name])
                                    if rep>=2:times[name].append(int(ns))
                            row['timing_ns']=times
                            row['timing_us']={k:float(np.median(t)/1000) for k,t in times.items()}
                        # Nearest comparison in exact codebook. Novel
                        # pair query has known-part codebook subset too;
                        # agreement there is retrieval consistency only.
                        exscore=unit(exact)@codebook.T;apscore=unit(d.value)@codebook.T
                        row['cleanup']=dict(exact=int(np.argmax(exscore)),approx=int(np.argmax(apscore)),
                            exact_known_subset=int(np.argmax(exscore[:32])),approx_known_subset=int(np.argmax(apscore[:32])),
                            max_score_diff=float(np.max(np.abs(exscore-apscore))))
                        if (digest(a),digest(b))!=input_pin or pin_obj.digest!=pin:
                            raise RuntimeError('transient support modified input')
                        result.append(row)
                ac=np.stack([unit(x) for x in approx_clean]);ix,jx=np.triu_indices(len(keys),1)
                exact_gram=codebook@codebook.T;approx_gram=ac@ac.T
                retrieval.append(dict(geometry=mode,left_role=i,right_role=j,width=w,
                    pairs=len(ix),exact_high_cos=int(np.sum(exact_gram[ix,jx]>.99)),
                    approx_high_cos=int(np.sum(approx_gram[ix,jx]>.99)),
                    gram_max_error=float(np.max(np.abs(exact_gram-approx_gram))),
                    gram_rmse=float(np.sqrt(np.mean((exact_gram[ix,jx]-approx_gram[ix,jx])**2)))))
    return dict(seed=seed,token_ids=ids.tolist(),source_hash=digest(table.bins),
        source_unique=len({v.tobytes() for v in table.bins}),physical_ticks=end-clock,
        tuple_plans={f'{i}-{j}':{'keys':keys,'triples':t} for (i,j),(keys,t) in plans.items()},rows=result,retrieval=retrieval)

def compressed(data):
    return lzma.compress(json.dumps(data,separators=(',',':'),allow_nan=False,
        default=lambda v:v.item() if isinstance(v,np.generic) else (_ for _ in ()).throw(TypeError(type(v).__name__))).encode(),preset=6)

def write_split(data,folder):
    index={k:v for k,v in data.items() if k not in ('fit','held')}
    index['receipts']=[]
    for split in ('fit','held'):
        for row in data[split]:
            name=f"sparsify_evidence_{row['seed']}.json.xz"
            payload=compressed(row)
            (folder/name).write_bytes(payload)
            index['receipts'].append(dict(split=split,seed=row['seed'],file=name,sha256=sha256(payload).hexdigest(),
                cases=len(row['rows']),bytes=len(payload)))
    (folder/'sparsify_evidence_index.json').write_text(json.dumps(index,indent=2,allow_nan=False))

def main():
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True)
    p.add_argument('--out',type=Path,default=None,help='optional monolithic compressed output; default lossless owner-split report')
    args=p.parse_args()
    # Disjoint from both previous actual SDR support/crossover studies, not
    # just within this one. 12 earlier owners consumed first 1536 IDs.
    bank=np.random.default_rng(13200).permutation(np.arange(32,50256))[BANK*12:BANK*18].reshape(-1,BANK)
    result=[]
    for seed,ids in zip(FIT+HELD,bank):
        result.append(run_seed(seed,ids,args.assets))
        print(seed,len(result[-1]['rows']),flush=True)
    data=dict(fit_seeds=FIT,held_seeds=HELD,strict_budget=STRICT,exploratory=(.05,.20),
        min_pair_savings=.15,uncertainty_limit=.25,sources_disjoint=bool(len(np.unique(bank))==bank.size),
        physical_ticks=sum(r['physical_ticks'] for r in result),fit=result[:3],held=result[3:],
        numpy=np.__version__,torch=torch.__version__,platform=platform.platform(),
        note='Actual SDR source/h and ephemeral masked operands only. No semantic labels or physical ticks. Fixed exact backend is prior independent fit dense32/64, direct256/512. Both amplitude factors unaltered in source h. Actual noise/uncertainty specified independently; known cleanup uses exact codebook.')
    if args.out is None:
        write_split(data,Path(__file__).parent)
    else:
        args.out.write_bytes(compressed(data))
    print('cases',sum(len(r['rows']) for r in result),'ticks',data['physical_ticks'],flush=True)

if __name__=='__main__':main()
