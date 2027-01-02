"""R02 reproducible prepared role-screen comparison, setup amortization included."""
from __future__ import annotations
import argparse,json,statistics,time,tracemalloc
from pathlib import Path
import numpy as np
from .fixtures import make_bank,activation,records
from .reading import LocalPhaseChart
from .role_screen import PreparedRoleSession,approximate_dot
from ziwago.memory.native_knowledge_core import Event,HarmonicCode,Layout,NativeKnowledgeCore,ROLES


def raw_blas(screen,c,a,threshold,limit):
    """Same prepared memory, unqualified approximate top-k latency floor."""
    q=c.fields[screen.role];q64=q.astype(np.float64);qn=np.linalg.norm(q);weights=dict(zip(a.zones,a.weights));hits=[]
    for block in screen.blocks:
        if block.zone not in weights:continue
        scores=np.clip(approximate_dot(block,q)/(block.native_norms*qn),-1,1)
        ids=np.flatnonzero(scores>=threshold)
        ranks=scores[ids]*weights[block.zone]
        if len(ids)>limit:
            cutoff=np.partition(ranks,-limit)[-limit]
            ix=ranks>=cutoff;ids=ids[ix];ranks=ranks[ix]
        local=sorted(((float(v),block.pages[int(ix)].key) for v,ix in zip(ranks,ids)),key=lambda t:(-t[0],t[1]))[:limit]
        hits.extend(local)
    hits.sort(key=lambda t:(-t[0],t[1]))
    return tuple(k for _,k in hits[:limit])


def benchmark_bank(bank,cases,label,measure_peak=False):
    n=len(bank.pages);budget=n*(64*8+3*4);s=PreparedRoleSession(bank,max_prepared_bytes=budget)
    setups=[];screens=[];first=cases[0][0];full=activation(bank,first)
    for i in range(3):
        t=time.perf_counter_ns();screens.append(s.prepare_role(i,first,full));setups.append((time.perf_counter_ns()-t)/1e6)
    assert s.prepared_bytes==budget
    if measure_peak:
        p=PreparedRoleSession(bank,max_prepared_bytes=budget);tracemalloc.start();hold=[p.prepare_role(i,first,full) for i in range(3)];_,peak=tracemalloc.get_traced_memory();tracemalloc.stop();del hold,p
    else:peak=None
    rows={m:dict(ms=[],payload=0,roles=0,digest=0,local_matrix_bytes=0,queries=0) for m in ('dense','screened','raw_blas')}
    parity=raw_key_parity=0;worst_bound=0.;group_qualifications=0
    group=[]
    for j,(c,i,threshold) in enumerate(cases):
        a=activation(bank,c);screen=screens[i];modes=('dense','screened','raw_blas') if j%2 else ('raw_blas','screened','dense');r={}
        for mode in modes:
            t=time.perf_counter_ns()
            if mode=='dense':v=s.read(c,a,active=(i,),threshold=threshold,limit=2,progressive=False);r[mode]=v
            elif mode=='screened':v=s.read_screened(screen,c,a,threshold=threshold,limit=2);r[mode]=v.receipt
            else:v=raw_blas(screen,c,a,threshold,2);r[mode]=v
            elapsed=(time.perf_counter_ns()-t)/1e6;z=rows[mode];z['ms'].append(elapsed);z['queries']+=1
            if mode!='raw_blas':
                ct=r[mode].counts;z['payload']+=ct.payload_bytes_read;z['roles']+=ct.roles_read;z['digest']+=ct.source_fingerprint_bytes
            if mode=='screened':
                z['local_matrix_bytes']+=v.stats.matrix_bytes_read;worst_bound=max(worst_bound,v.stats.max_cos_error_bound)
            elif mode=='raw_blas':z['local_matrix_bytes']+=screen.logical_bytes
        assert records(r['dense'])==records(r['screened']);parity+=1
        raw_key_parity+=int(tuple(h.page.key for h in r['dense'].hits)==r['raw_blas'])
        group.append(r['screened'])
        if len(group)==3:
            assert all(x is y for x,y in zip(s.qualify_results(*group),group));group_qualifications+=1;group=[]
    for m in rows.values():m['median_ms']=statistics.median(m['ms']);m['mean_ms']=statistics.mean(m.pop('ms'))
    dt=rows['dense']['mean_ms']-rows['screened']['mean_ms']
    # Query allocation (not RSS) for one held request, outside timing.
    example=cases[0];cq,ri,tt=example;aq=activation(bank,cq);query_peaks={}
    for mode in ('dense','screened'):
        tracemalloc.start()
        if mode=='dense':v=s.read(cq,aq,active=(ri,),threshold=tt,limit=2,progressive=False)
        else:v=s.read_screened(screens[ri],cq,aq,threshold=tt,limit=2)
        _,query_peaks[mode]=tracemalloc.get_traced_memory();tracemalloc.stop();del v
    # Full result control: no threshold, no truncation. No candidate can be
    # excluded and the prepared screen is just overhead.
    c,i,_=cases[0];a=activation(bank,c);t=time.perf_counter_ns();d=s.read(c,a,active=(i,),limit=None,threshold=-1);dense_all_time=(time.perf_counter_ns()-t)/1e6
    t=time.perf_counter_ns();p=s.read_screened(screens[i],c,a,limit=None,threshold=-1);screen_all_time=(time.perf_counter_ns()-t)/1e6
    assert records(d)==records(p.receipt) and p.stats.rows_exact==n
    return dict(label=label,pages=n,width=bank.layout.width,page_bytes=bank.page_bytes,prepared_logical_budget_bytes=budget,
                prepared_array_bytes=s.prepared_bytes,build_source_bytes=sum(x.build_source_bytes for x in screens),
                build_ms_by_role=setups,build_ms_total=sum(setups),python_setup_peak_bytes=peak,python_query_peak_bytes_example=query_peaks,
                time_break_even_queries=(sum(setups)/dt if dt>0 else None),max_cos_error_bound=worst_bound,
                parity=parity,raw_unqualified_topkey_parity=raw_key_parity,group_qualifications=group_qualifications,arms=rows,
                exhaustive=dict(exact_rows=p.stats.rows_exact,dense_ms=dense_all_time,screened_ms=screen_all_time,parity=True))


def synthetic(seed,width,n,groups):
    b,rng=make_bank(seed,width,n,8);pin=b.fingerprint();pages=b.pages;cases=[]
    for j in range(groups):
        choice=rng.choice(n,3,replace=False)
        c=HarmonicCode.from_fields(b.layout,[pages[int(k)].code.fields[i]+rng.normal(0,.05+(j%3)*.10,size=b.layout.roles[i]) for i,k in enumerate(choice)])
        if j%5==0:c=HarmonicCode.from_fields(b.layout,[rng.normal(size=d) for d in b.layout.roles])
        for i in range(3):cases.append((c,i,.55 if j%5==0 else .2))
    out=benchmark_bank(b,cases,f'synthetic_{seed}',measure_peak=n==512)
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
    r=dict(scope='detached exact role-read ranking; prepared matrices read locally; synthetic Event receipts not Flat physical evidence',
           panels=[synthetic(s,w,n,a.groups) for s,w,n in ((73501,256,512),(73507,512,2048),(73509,256,8192))])
    if a.hapt:r['panels'].append(hapt(a.hapt))
    data=json.dumps(r,indent=2,sort_keys=True);a.output.write_text(data+'\n');print(data)

if __name__=='__main__':main()
