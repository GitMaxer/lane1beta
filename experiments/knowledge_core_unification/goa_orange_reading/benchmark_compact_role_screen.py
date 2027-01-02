"""R04 identical source payload, four bounded ephemeral storage formats."""
from __future__ import annotations
import argparse,json,statistics,time,tracemalloc
from pathlib import Path
import numpy as np
from .fixtures import make_bank,activation,records
from .reading import LocalReadingSession,LocalPhaseChart
from .role_screen import PreparedRoleSession,STORAGES
from .benchmark_role_screen import raw_blas
from ziwago.memory.native_knowledge_core import Event,HarmonicCode,Layout,NativeKnowledgeCore,ROLES


def benchmark_bank(bank,cases,label,measure_setup_peak=True):
    n=len(bank.pages);budget=n*(64*8+3*4);first=cases[0][0];full=activation(bank,first)
    results={};truth=[];baseline_ms=[];baseline_source=baseline_roles=baseline_digest=0
    # Independent low-memory baseline before any prepared arrays exist.
    ds=LocalReadingSession(bank)
    for c,i,threshold in cases:
        a=activation(bank,c);t=time.perf_counter_ns();r=ds.read(c,a,active=(i,),threshold=threshold,limit=2,progressive=False);baseline_ms.append((time.perf_counter_ns()-t)/1e6)
        truth.append(records(r));baseline_source+=r.counts.payload_bytes_read;baseline_roles+=r.counts.roles_read;baseline_digest+=r.counts.source_fingerprint_bytes
    del ds,r
    # Prepare only ONE storage format at a time; the other schemes do not
    # consume RAM/cache. Alternating exact dense and screened timings within
    # each scheme control shared CPU fluctuations. Retained cap is identical.
    for storage in STORAGES:
        expected=n*(64*STORAGES[storage].itemsize+3*4)
        if measure_setup_peak:
            probe=PreparedRoleSession(bank,max_prepared_bytes=budget);tracemalloc.start();keep=[probe.prepare_role(i,first,full,storage=storage) for i in range(3)];_,peak=tracemalloc.get_traced_memory();tracemalloc.stop();del keep,probe
        else:peak=None
        s=PreparedRoleSession(bank,max_prepared_bytes=budget);t=time.perf_counter_ns();screens=[s.prepare_role(i,first,full,storage=storage) for i in range(3)];setup=(time.perf_counter_ns()-t)/1e6
        assert s.prepared_bytes==expected
        z=dict(prepared_array_bytes=expected,setup_ms=setup,python_setup_peak_bytes=peak,
               build_source_bytes=sum(x.build_source_bytes for x in screens),ms=[],dense_ms=[],raw_ms=[],exact=0,raw_topkey_exact=0,roles_exact=0,source_bytes=0,
               digest_bytes=0,local_matrix_bytes=0,promotion_bytes=0,promotion_peak_bytes=0,max_cos_error_bound=0.)
        ds=LocalReadingSession(bank)
        for j,(c,i,threshold) in enumerate(cases):
            a=activation(bank,c);screen=screens[i];modes=('dense','screen','raw') if j%2 else ('raw','screen','dense');rr={}
            for m in modes:
                t=time.perf_counter_ns()
                if m=='dense':v=ds.read(c,a,active=(i,),threshold=threshold,limit=2,progressive=False);rr[m]=v;z['dense_ms'].append((time.perf_counter_ns()-t)/1e6)
                elif m=='screen':
                    x=s.read_screened(screen,c,a,threshold=threshold,limit=2);elapsed=(time.perf_counter_ns()-t)/1e6;rr[m]=x.receipt;z['ms'].append(elapsed)
                    z['roles_exact']+=x.stats.rows_exact;z['source_bytes']+=x.receipt.counts.payload_bytes_read;z['digest_bytes']+=x.receipt.counts.source_fingerprint_bytes
                    z['local_matrix_bytes']+=x.stats.matrix_bytes_read;z['promotion_bytes']+=x.stats.promotion_bytes_total;z['promotion_peak_bytes']=max(z['promotion_peak_bytes'],x.stats.promotion_peak_bytes);z['max_cos_error_bound']=max(z['max_cos_error_bound'],x.stats.max_cos_error_bound)
                else:v=raw_blas(screen,c,a,threshold,2);z['raw_ms'].append((time.perf_counter_ns()-t)/1e6);rr[m]=v
            assert records(rr['dense'])==truth[j]==records(rr['screen']);ds.qualify_result(rr['dense'],activation=a);s.qualify_result(rr['screen'],activation=a);z['exact']+=1
            z['raw_topkey_exact']+=int(rr['raw']==tuple(h.page.key for h in rr['dense'].hits))
        z['median_ms']=statistics.median(z['ms']);z['mean_ms']=statistics.mean(z.pop('ms'));z['raw_median_ms']=statistics.median(z.pop('raw_ms'))
        z['paired_dense_median_ms']=statistics.median(z['dense_ms']);dm=statistics.mean(z.pop('dense_ms'));z['paired_dense_mean_ms']=dm
        z['break_even_queries']=z['setup_ms']/(dm-z['mean_ms']) if dm>z['mean_ms'] else None
        c,i,t=cases[0];a=activation(bank,c);tracemalloc.start();x=s.read_screened(screens[i],c,a,threshold=t,limit=2);_,peak=tracemalloc.get_traced_memory();tracemalloc.stop();del x;z['python_query_peak_bytes_example']=peak
        start=time.perf_counter_ns();r=s.read_screened(screens[i],c,a,threshold=-1,limit=None);z['exhaustive_ms']=(time.perf_counter_ns()-start)/1e6
        reference=ds.read(c,a,active=(i,),threshold=-1,limit=None);assert records(r.receipt)==records(reference);assert r.stats.rows_exact==n;z['exhaustive_exact_rows']=n
        results[storage]=z
        del screens,screen,s,ds,r,reference,rr
    return dict(label=label,pages=n,width=bank.layout.width,page_bytes=bank.page_bytes,same_max_array_budget_bytes=budget,queries=len(cases),
                dense=dict(median_ms=statistics.median(baseline_ms),mean_ms=statistics.mean(baseline_ms),source_bytes=baseline_source,roles_exact=baseline_roles,digest_bytes=baseline_digest,prepared_array_bytes=0),models=results)


def synthetic(seed,width,n,groups):
    b,rng=make_bank(seed,width,n,8);pin=b.fingerprint();pages=b.pages;cases=[]
    for j in range(groups):
        choice=rng.choice(n,3,replace=False)
        c=HarmonicCode.from_fields(b.layout,[pages[int(k)].code.fields[i]+rng.normal(0,.05+(j%3)*.10,size=b.layout.roles[i]) for i,k in enumerate(choice)])
        if j%5==0:c=HarmonicCode.from_fields(b.layout,[rng.normal(size=d) for d in b.layout.roles])
        for i in range(3):cases.append((c,i,.55 if j%5==0 else .2))
    out=benchmark_bank(b,cases,f'synthetic_{seed}',measure_setup_peak=n==512)
    assert b.fingerprint()==pin;out['bank_unchanged']=True
    return out


def hapt(path,seed=73321):
    from .benchmark_hapt import load,HAPT_SHA
    ob=load(path);rng=np.random.default_rng(seed);users=rng.permutation(sorted(set(r[1] for r in ob)))
    fit_users=set(map(int,users[:15]));held_users=set(map(int,users[15:]));fit=[x for x in ob if x[1] in fit_users];held=[x for x in ob if x[1] in held_users]
    mean=np.stack([x[3] for x in fit]).mean(0);sd=np.maximum(np.stack([x[3] for x in fit]).std(0),1e-6)
    lay=Layout();chart=LocalPhaseChart.gaussian(lay,8,seed+7,bandwidth=np.sqrt(8.))
    base=HarmonicCode(lay,tuple(np.tile([1./np.sqrt(d//2),0.],d//2).astype(np.float32) for d in lay.roles))
    def encode(row):
        c=base
        for i,r in enumerate(ROLES):c=chart.orient(c,((row[3]-mean)/sd)[i],(r,))
        return c
    b=NativeKnowledgeCore(8,lay,capacity=len(fit),seed=seed)
    for i,r in enumerate(fit):
        c=encode(r);z=i%b.zones;a=b.plan(c,[float(k==z) for k in range(b.zones)],[0.]*b.zones,[.5]*4,1)
        assert b.acquire(r[0],c,a,Event(c.fingerprint,i+1,z,1,1,.95,True))
    pin=b.fingerprint();cases=[(encode(r),i,.2) for r in held for i in range(3)]
    out=benchmark_bank(b,cases,'real_HAPT_actor_held');assert b.fingerprint()==pin
    out.update(bank_unchanged=True,source_sha=HAPT_SHA,fit_participants=sorted(fit_users),held_participants=sorted(held_users),held_windows=len(held),fit_windows=len(fit))
    return out


def main():
    p=argparse.ArgumentParser();p.add_argument('--groups',type=int,default=16);p.add_argument('--hapt',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    r=dict(scope='detached exact native role receipt parity; same source payload, same memory cap ceiling, one storage scheme resident at a time, different actual retained arrays; integer promotion scratch reported separately; paired exact direct score, setup and live qualifications measured separately (qualifications excluded from score timing)',
           panels=[synthetic(s,w,n,a.groups) for s,w,n in ((73501,256,512),(73507,512,2048),(73509,256,8192))])
    if a.hapt:r['panels'].append(hapt(a.hapt))
    data=json.dumps(r,indent=2,sort_keys=True);a.output.write_text(data+'\n');print(data)

if __name__=='__main__':main()
