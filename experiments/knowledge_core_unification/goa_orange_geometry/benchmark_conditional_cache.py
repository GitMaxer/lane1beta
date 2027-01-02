"""GEO07 repeated conditional reads: pinned direct vs ephemeral vs prepared.

All score vectors and ordered top-32 compared bitwise on identical source
coordinates/context and model. All arms check the same complete FIT/CAL pin.
Timing includes a prepared query's radial work; bank prep and common pin bind
measured separately. Real HAPT runs are diagnostic only if CAL did not choose
conditional curvature. No native/HKB calls or quality claims from parity.
"""
from __future__ import annotations
import argparse,json,time
from pathlib import Path
import numpy as np
from .benchmark import timings
from .benchmark_conditional import world_batch,fit_models,make_real_batches
from .benchmark_hapt import load,HAPT_SHA
from .conditional_read_cache import ConditionalReadPin,ConditionalPreparedBank,pinned_direct,pinned_direct_strong,ephemeral_score,_groups_and_masks


def points(rng,n,dims):
    out=[]
    for d in dims:
        x=rng.normal(size=(n,d));x/=np.linalg.norm(x,axis=1,keepdims=True)
        out.append(x*rng.uniform(.02,1.1,size=(n,1)))
    return np.concatenate(out,axis=-1)


def contexts(rng,n,i,k,regime):
    if regime=='pure':return np.eye(k)[i%k]
    if regime=='two':
        c=np.zeros(k);a=i%k;b=(a+1)%k;z=rng.uniform(.2,.8);c[a]=z;c[b]=1-z;return c
    if regime=='mixed':return rng.dirichlet(np.ones(k))
    if regime=='row_sparse':return np.eye(k)[rng.integers(0,k,n)]
    raise ValueError(regime)


def scratch(metric,c,n):
    c=np.broadcast_to(c,(n,len(metric.charts)));groups,keys=_groups_and_masks(metric,c)
    # Logical explicit key values and boolean masks, not peak allocator RSS or
    # shared coordinate and chart-wise stack intermediates.
    return dict(active_groups=len(groups),active_keys=len(keys),ephemeral_explicit_cache_bytes=(n*len(keys)*8 if len(groups)>1 else 0)+n*(len(groups)+len(keys)),prepared_explicit_cache_bytes=n*len(keys)*8+n*(len(groups)+len(keys)))


def domain_stress(metric,pin,raw):
    pos=[(a,j,k) for a,chart in enumerate(metric.charts) for j,k in enumerate(chart.curvatures) if k>0]
    if not pos:return None
    a,j,k=pos[0];x=raw[:64].copy();q=raw[0].copy();off=sum(metric.dims[:j]);x[0,off:off+metric.dims[j]]=0;x[0,off]=1.01*np.pi/(2*np.sqrt(k))
    ids=tuple(f'stress:{i}' for i in range(len(x)));p=pin.digest;v=metric.source_version
    bank=ConditionalPreparedBank(metric,pin,x,ids,source_version=v,pin_digest=p)
    excluded=np.ones(len(metric.charts));excluded[a]=0;excluded/=excluded.sum();c=np.broadcast_to(np.ones(len(metric.charts))/len(metric.charts),(len(x),len(metric.charts))).copy();c[0]=excluded
    def arms(c):return (lambda:pinned_direct(metric,pin,q,x,c,source_version=v,pin_digest=p),lambda:pinned_direct_strong(metric,pin,q,x,c,source_version=v,pin_digest=p),lambda:ephemeral_score(metric,pin,q,x,c,source_version=v,pin_digest=p),lambda:bank.score(q,c,source_version=v,pin_digest=p,bank_digest=bank.bank_sha256))
    good=[f() for f in arms(c)]
    for observed in good[1:]:np.testing.assert_array_equal(good[0],observed)
    bad=c.copy();bad[0]=excluded*(1-1e-9);bad[0,a]=1e-9
    refusals=0
    for f in arms(bad):
        try:f()
        except ValueError:refusals+=1
    if refusals!=4:raise AssertionError('active invalid chart refusal mismatch')
    return dict(zero_share_exact_scores=len(x),active_invalid_refusals=refusals,invalid_candidate_count=sum(bank.invalid_rows_by_radial_key.values()))


def _measure_regime(metric,pin,raw,ids,queries,ctxs,*,regime,setup_repeats=5,read_repeats=7):
    v=metric.source_version;p=pin.digest
    make=lambda:ConditionalPreparedBank(metric,pin,raw,ids,source_version=v,pin_digest=p)
    bank=make();setup=timings(make,n=setup_repeats)
    all_times={k:[] for k in ('direct','strong','ephemeral','prepared')};exact_s=exact_e=exact_p=top_s=top_e=top_p=0;max_s=max_e=max_p=0.;scratch_rows=[]
    for i,(query,ctx) in enumerate(zip(queries,ctxs)):
        def direct():return pinned_direct(metric,pin,query,raw,ctx,source_version=v,pin_digest=p)
        def strong():return pinned_direct_strong(metric,pin,query,raw,ctx,source_version=v,pin_digest=p)
        def ephemeral():return ephemeral_score(metric,pin,query,raw,ctx,source_version=v,pin_digest=p)
        def prepared():return bank.score(query,ctx,source_version=v,pin_digest=p,bank_digest=bank.bank_sha256)
        a,s,b,c=direct(),strong(),ephemeral(),prepared();exact_s+=int(np.sum(a==s));exact_e+=int(np.sum(a==b));exact_p+=int(np.sum(a==c));max_s=max(max_s,float(np.max(np.abs(a-s))));max_e=max(max_e,float(np.max(np.abs(a-b))));max_p=max(max_p,float(np.max(np.abs(a-c))))
        top=np.argsort(a,kind='stable')[:32];top_s+=int(np.array_equal(top,np.argsort(s,kind='stable')[:32]));top_e+=int(np.array_equal(top,np.argsort(b,kind='stable')[:32]));top_p+=int(np.array_equal(top,np.argsort(c,kind='stable')[:32]))
        if max_s or max_e or max_p:raise AssertionError('conditional read cache is not bitwise exact')
        fns=[direct,strong,ephemeral,prepared];fns=fns[i%4:]+fns[:i%4]
        for f in fns:all_times[f.__name__].append(timings(f,n=read_repeats))
        scratch_rows.append(scratch(metric,ctx,len(raw)))
    totals=len(raw)*len(queries)
    if exact_s!=totals or exact_e!=totals or exact_p!=totals or top_s!=len(queries) or top_e!=len(queries) or top_p!=len(queries):raise AssertionError('conditional cache ranking parity failed')
    ms={k:float(np.median(t)) for k,t in all_times.items()}
    return dict(regime=regime,candidates=len(raw),queries=len(queries),exact_strong_scores=exact_s,exact_ephemeral_scores=exact_e,exact_prepared_scores=exact_p,total_scores=totals,exact_strong_top32=top_s,exact_ephemeral_top32=top_e,exact_prepared_top32=top_p,max_strong_delta=max_s,max_ephemeral_delta=max_e,max_prepared_delta=max_p,raw_numeric_nbytes=bank.raw_numeric_nbytes,prepared_numeric_nbytes=bank.numeric_nbytes,candidate_id_utf8_bytes=bank.source_id_utf8_bytes,radial_keys=bank.radial_keys,bank_prep_median_ms=setup,read_median_ms=ms,strong_speedup_vs_original=ms['direct']/ms['strong'],ephemeral_speedup_vs_direct=ms['strong']/ms['ephemeral'],prepared_speedup_vs_direct=ms['strong']/ms['prepared'],prepared_speedup_vs_ephemeral=ms['ephemeral']/ms['prepared'],break_even_reads_vs_direct=setup/(ms['strong']-ms['prepared']) if ms['strong']>ms['prepared'] else None,break_even_reads_vs_ephemeral=setup/(ms['ephemeral']-ms['prepared']) if ms['ephemeral']>ms['prepared'] else None,read_per_query_ms=all_times,logical_ephemeral_explicit_cache_bytes=max(s['ephemeral_explicit_cache_bytes'] for s in scratch_rows),logical_prepared_explicit_cache_bytes=max(s['prepared_explicit_cache_bytes'] for s in scratch_rows),max_active_keys=max(s['active_keys'] for s in scratch_rows),actual_hkb_calls=0)


def run_panel(seed,dims,n=4096,queries_n=8,read_repeats=7):
    rng=np.random.default_rng(seed);rotations=tuple(np.linalg.qr(rng.normal(size=(d,2)))[0].T for d in dims)
    fit=world_batch(seed+1,'fit','analytic-conflict',dims,rotations,720);pure=world_batch(seed+2,'cal-pure','analytic-conflict',dims,rotations,360);mixed=world_batch(seed+3,'cal-mixed','analytic-conflict',dims,rotations,360)
    models,_,info=fit_models(dims,fit,pure,mixed);metric=models['conditional'];t0=time.perf_counter();pin=ConditionalReadPin.bind(metric,fit,pure,mixed);pin_ms=1000*(time.perf_counter()-t0)
    raw=points(rng,n,dims);queries=points(rng,queries_n,dims);queries[0]=raw[0];queries[1]=0
    ids=tuple(f'controlled:{seed}:{i}' for i in range(n));rows=[]
    stress=domain_stress(metric,pin,raw)
    for regime in ('pure','two','mixed','row_sparse'):
        ctx=[contexts(rng,n,i,len(metric.charts),regime) for i in range(queries_n)]
        row=_measure_regime(metric,pin,raw,ids,queries,ctx,regime=regime,read_repeats=read_repeats)
        row.update(seed=seed,width=sum(dims),dims=dims,world='controlled',selected_metric=info['selected'],signatures=metric.signatures,pin_bind_ms=pin_ms,pin_sha256=pin.digest,fit_sha256=pin.fit_sha256,pure_cal_sha256=pin.pure_cal_sha256,mixed_cal_sha256=pin.mixed_cal_sha256,domain_stress=stress)
        rows.append(row)
    return rows


def run_hapt(path,seeds,read_repeats=7):
    records,rejects=load(path);dims=(24,24,16);rows=[]
    for seed in seeds:
        fit,pure,mixed,held,groups,projection_bytes=make_real_batches(records,seed,dims);models,_,info=fit_models(dims,fit,pure,mixed);metric=models['conditional'];t0=time.perf_counter();pin=ConditionalReadPin.bind(metric,fit,pure,mixed);pin_ms=1000*(time.perf_counter()-t0)
        rng=np.random.default_rng(seed+333);n=len(held.left);raw=held.right;ids=held.evidence_ids
        # Same actual held source coordinate pairs, compare repeated outcomes
        # under the original context and counterfactual query contexts. Only
        # exact kernel parity is claimed; no targets supplied for invented cues.
        ctxs=[held.context,np.eye(3)[0],np.eye(3)[1],np.eye(3)[2],rng.dirichlet(np.ones(3)),np.eye(3)[rng.integers(0,3,n)]]
        row=_measure_regime(metric,pin,raw,ids,[held.left]*len(ctxs),ctxs,regime='actual_aligned_contexts',read_repeats=read_repeats)
        row.update(seed=seed,width=sum(dims),dims=dims,world='HAPT',selected_metric=info['selected'],signatures=metric.signatures,pin_bind_ms=pin_ms,pin_sha256=pin.digest,fit_sha256=pin.fit_sha256,pure_cal_sha256=pin.pure_cal_sha256,mixed_cal_sha256=pin.mixed_cal_sha256,participants=[g.tolist() for g in groups],shared_projection_numeric_nbytes=projection_bytes,dataset_sha256=HAPT_SHA)
        rows.append(row)
    return rows,dict(source='https://doi.org/10.24432/C54G7M',archive_sha256=HAPT_SHA,participants=len(set(r[0] for r in records)),events=len(records),rejected=rejects,observational=True,quality_claim=False)


def aggregate(rows):
    out={}
    for world,width,regime in sorted({(r['world'],r['width'],r['regime']) for r in rows}):
        rr=[r for r in rows if (r['world'],r['width'],r['regime'])==(world,width,regime)]
        out[f'{world}/{width}D/{regime}']=dict(panels=len(rr),candidates=rr[0]['candidates'],queries=sum(r['queries'] for r in rr),exact_strong_scores=sum(r['exact_strong_scores'] for r in rr),exact_ephemeral_scores=sum(r['exact_ephemeral_scores'] for r in rr),exact_prepared_scores=sum(r['exact_prepared_scores'] for r in rr),total_scores=sum(r['total_scores'] for r in rr),exact_strong_top32=sum(r['exact_strong_top32'] for r in rr),exact_ephemeral_top32=sum(r['exact_ephemeral_top32'] for r in rr),exact_prepared_top32=sum(r['exact_prepared_top32'] for r in rr),max_delta=max(max(r['max_strong_delta'],r['max_ephemeral_delta'],r['max_prepared_delta']) for r in rr),median_strong_speedup_vs_original=float(np.median([r['strong_speedup_vs_original'] for r in rr])),median_ephemeral_speedup=float(np.median([r['ephemeral_speedup_vs_direct'] for r in rr])),median_prepared_speedup=float(np.median([r['prepared_speedup_vs_direct'] for r in rr])),median_prepared_vs_ephemeral=float(np.median([r['prepared_speedup_vs_ephemeral'] for r in rr])),ephemeral_faster_panels=sum(r['ephemeral_speedup_vs_direct']>1 for r in rr),prepared_faster_panels=sum(r['prepared_speedup_vs_direct']>1 for r in rr),prepared_faster_than_ephemeral_panels=sum(r['prepared_speedup_vs_ephemeral']>1 for r in rr),mean_read_ms={k:float(np.mean([r['read_median_ms'][k] for r in rr])) for k in ('direct','strong','ephemeral','prepared')},mean_bank_prep_ms=float(np.mean([r['bank_prep_median_ms'] for r in rr])),mean_pin_bind_ms=float(np.mean([r['pin_bind_ms'] for r in rr])),median_break_even_vs_direct=float(np.median([r['break_even_reads_vs_direct'] for r in rr if r['break_even_reads_vs_direct'] is not None])) if any(r['break_even_reads_vs_direct'] is not None for r in rr) else None,median_break_even_vs_ephemeral=float(np.median([r['break_even_reads_vs_ephemeral'] for r in rr if r['break_even_reads_vs_ephemeral'] is not None])) if any(r['break_even_reads_vs_ephemeral'] is not None for r in rr) else None,raw_numeric_bytes=rr[0]['raw_numeric_nbytes'],prepared_numeric_bytes=rr[0]['prepared_numeric_nbytes'],max_explicit_ephemeral_scratch_bytes=max(r['logical_ephemeral_explicit_cache_bytes'] for r in rr),max_explicit_prepared_scratch_bytes=max(r['logical_prepared_explicit_cache_bytes'] for r in rr),max_active_keys=max(r['max_active_keys'] for r in rr))
    return out


def run(seeds=(32901,32909,32911,32917),dims_list=((24,24,16),(96,96,64),(192,192,128)),n=4096,queries_n=8,read_repeats=7,hapt=None):
    rows=[row for seed in seeds for dims in dims_list for row in run_panel(seed,dims,n=n,queries_n=queries_n,read_repeats=read_repeats)]
    hmeta=None
    if hapt:
        real,hmeta=run_hapt(hapt,(18701,18713,18719,18731,18743,18749)[:len(seeds)],read_repeats=read_repeats);rows.extend(real)
    return dict(scope='Detached exact conditional metric read cache; compare original GEO06 direct and stronger no-cache direct without redundant broadcast copies. Main speedups versus stronger direct. No HKB/native, no approximation. Pin is identity, not quality or source authority. Row-aligned HAPT scores include diagnostic contexts, not target accuracy.',source_pin='all arms verify exact model and FIT+pure/mixed CAL SHA identities; prepared checks candidate ID/coordinate SHA too',memory='resident numeric bytes include raw coordinates once, curved radial scalars and explicit per-row validity masks; candidate IDs UTF8 and explicit key/mask scratch separately; no peak RSS claim',hapt=hmeta,rows=rows,summary=aggregate(rows))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=Path(__file__).with_name('GEO07_CONDITIONAL_CACHE_RESULTS.json'));p.add_argument('--hapt',type=Path);p.add_argument('--quick',action='store_true');a=p.parse_args()
    r=run(seeds=(32901,) if a.quick else (32901,32909,32911,32917),n=512 if a.quick else 4096,queries_n=4 if a.quick else 8,read_repeats=5 if a.quick else 7,hapt=a.hapt);a.output.write_text(json.dumps(r,indent=2,sort_keys=True)+'\n');print(json.dumps(r['summary'],indent=2))
