"""R08 paired strongest full progressive C vs prepared multi-role screens."""
from __future__ import annotations
import argparse,json,statistics,time,tracemalloc
from pathlib import Path
import numpy as np
from .fixtures import make_bank,activation,records
from .reading import LocalReadingSession,LocalPhaseChart
from .role_screen import STORAGES
from .multi_screen import MultiScreenSession,_blocks
from ziwago.memory.native_knowledge_core import Event,HarmonicCode,Layout,NativeKnowledgeCore,ROLES


class CountingBank(NativeKnowledgeCore):
    calls=0
    @property
    def pages(self):
        self.calls+=1
        return super().pages


def evaluate(bank,cases,active,label,measure_peak=True):
    n=len(bank.pages);ids=_blocks(active);dims=sum(bank.layout.slices[i].stop-bank.layout.slices[i].start for i in ids);budget=n*(dims*8+len(ids)*12)
    results={};truth=[];baseline_ms=[];baseline_payload=baseline_pairs=baseline_query=0;ds=LocalReadingSession(bank)
    for c,t,k,kw in cases:
        a=activation(bank,c);start=time.perf_counter_ns();r=ds.read(c,a,active=active,threshold=t,limit=k,**kw);baseline_ms.append((time.perf_counter_ns()-start)/1e6)
        truth.append(records(r));baseline_payload+=r.counts.payload_bytes_read;baseline_pairs+=r.counts.interaction_blocks_read;baseline_query+=r.counts.query_interactions
    del ds,r
    first=cases[0][0];full=activation(bank,first)
    for storage in STORAGES:
        if measure_peak:
            probe=MultiScreenSession(bank,max_prepared_bytes=budget);tracemalloc.start();pp=probe.prepare_C(first,full,active=active,storage=storage);_,setup_peak=tracemalloc.get_traced_memory();tracemalloc.stop();del probe,pp
        else:setup_peak=None
        old=bank.calls;start=time.perf_counter_ns();s=MultiScreenSession(bank,max_prepared_bytes=budget);prepared=s.prepare_C(first,full,active=active,storage=storage);setup_ms=(time.perf_counter_ns()-start)/1e6;setup_calls=bank.calls-old
        assert setup_calls==1
        expected=n*(dims*STORAGES[storage].itemsize+len(ids)*(28 if storage.startswith('int')else 12));assert prepared.logical_bytes==expected
        ds=LocalReadingSession(bank);stats=dict(prepared_array_bytes=expected,setup_ms=setup_ms,setup_authority_calls=setup_calls,python_setup_peak_bytes=setup_peak,build_source_bytes=prepared.build_source_bytes,
             ms=[],dense_ms=[],qualify_ms=[],dense_qualify_ms=[],exact=0,source_bytes=0,local_matrix_bytes=0,promotion_bytes=0,promotion_peak_bytes=0,max_block_error=0.,zero_cosine_rows=0,
             pages_exact=0,screen_blocks_read=0,dense_source_bytes=0,dense_pairs_read=0,dense_query_interactions=0,screen_query_interactions=0,
             receipt_digest_bytes=0,qualifier_hash_bytes=0,score_authority_calls=0,qualification_authority_calls=0)
        for j,(c,t,k,kw) in enumerate(cases):
            a=activation(bank,c);order=('dense','screen')if j%2 else ('screen','dense');rr={}
            for m in order:
                before=bank.calls;start=time.perf_counter_ns()
                if m=='dense':v=ds.read(c,a,active=active,threshold=t,limit=k,**kw);rr[m]=v;stats['dense_ms'].append((time.perf_counter_ns()-start)/1e6);stats['dense_source_bytes']+=v.counts.payload_bytes_read;stats['dense_pairs_read']+=v.counts.interaction_blocks_read;stats['dense_query_interactions']+=v.counts.query_interactions
                else:
                    x=s.read_screened_C(prepared,c,a,threshold=t,limit=k,**kw);stats['ms'].append((time.perf_counter_ns()-start)/1e6);rr[m]=x.receipt;stats['source_bytes']+=x.receipt.counts.payload_bytes_read
                    stats['local_matrix_bytes']+=x.stats.local_matrix_bytes_read;stats['promotion_bytes']+=x.stats.promotion_bytes_total;stats['promotion_peak_bytes']=max(stats['promotion_peak_bytes'],x.stats.promotion_peak_bytes);stats['max_block_error']=max(stats['max_block_error'],x.stats.max_block_cos_error_bound);stats['zero_cosine_rows']+=x.stats.zero_cosine_rows
                    stats['pages_exact']+=x.stats.pages_exact;stats['screen_blocks_read']+=x.stats.exact_blocks_read;stats['screen_query_interactions']+=x.receipt.counts.query_interactions;stats['receipt_digest_bytes']+=x.receipt.counts.source_fingerprint_bytes;stats['qualifier_hash_bytes']+=sum(h.page.payload.nbytes for h in x.receipt.hits)
                    stats['score_authority_calls']+=bank.calls-before
                before=bank.calls;start=time.perf_counter_ns()
                if m=='screen':s.qualify_result(rr[m],activation=a);stats['qualify_ms'].append((time.perf_counter_ns()-start)/1e6);stats['qualification_authority_calls']+=bank.calls-before
                else:ds.qualify_result(rr[m],activation=a);stats['dense_qualify_ms'].append((time.perf_counter_ns()-start)/1e6)
            assert truth[j]==records(rr['dense'])==records(rr['screen']);stats['exact']+=1
        for m in ('ms','dense_ms','qualify_ms','dense_qualify_ms'):
            stats['median_'+m]=statistics.median(stats[m]);stats['mean_'+m]=statistics.mean(stats.pop(m))
        dt=stats['mean_dense_ms']-stats['mean_ms'];stats['break_even_queries']=setup_ms/dt if dt>0 else None
        stats['one_off_ms_estimate']=setup_ms+stats['median_ms']
        c,_,_,kw=cases[0];a=activation(bank,c);tracemalloc.start();x=s.read_screened_C(prepared,c,a,threshold=cases[0][1],limit=cases[0][2],**kw);_,peak=tracemalloc.get_traced_memory();tracemalloc.stop();del x;stats['python_query_peak_example']=peak
        start=time.perf_counter_ns();r=s.read_screened_C(prepared,c,a,threshold=-1,limit=None,**kw);stats['exhaustive_ms']=(time.perf_counter_ns()-start)/1e6
        start=time.perf_counter_ns();d=ds.read(c,a,active=active,threshold=-1,limit=None,**kw);stats['exhaustive_direct_ms']=(time.perf_counter_ns()-start)/1e6
        assert records(r.receipt)==records(d) and r.stats.pages_exact==n;stats['exhaustive_exact_pages']=n
        assert stats['score_authority_calls']==0 and stats['qualification_authority_calls']==len(cases)
        results[storage]=stats;del prepared,s,ds,r,d,rr
    return dict(label=label,pages=n,width=bank.layout.width,active=active,block_width=dims,page_bytes=bank.page_bytes,same_max_array_budget_bytes=budget,queries=len(cases),
                independent_direct_median_ms=statistics.median(baseline_ms),independent_direct_payload_bytes=baseline_payload,independent_direct_pairs_read=baseline_pairs,independent_direct_query_interactions=baseline_query,models=results)


def synthetic(seed,width,n,active,queries):
    b,rng=make_bank(seed,width,n,8,bank_type=CountingBank);pin=b.fingerprint();pages=b.pages;chart=LocalPhaseChart.gaussian(b.layout,2,seed+7);cases=[]
    for j in range(queries):
        target=pages[int(rng.integers(0,n))];c=HarmonicCode.from_fields(b.layout,[v+rng.normal(0,.15,size=len(v)) for v in target.code.fields]);kw={};t=.2
        if j%5==0:c=HarmonicCode.from_fields(b.layout,[rng.normal(size=d) for d in b.layout.roles]);t=.55
        if j%4==1:
            delta=rng.normal(size=2)*.3;c=chart.orient(c,-delta,('object','context'));kw=dict(chart=chart,delta=delta,phase_roles=('object','context'))
        cases.append((c,t,2,kw))
    out=evaluate(b,cases,active,f'synthetic_{seed}',measure_peak=n==512);assert b.fingerprint()==pin;out['bank_unchanged']=True
    return out


def hapt(path,seed=73321):
    from .benchmark_hapt import load,HAPT_SHA
    ob=load(path);rng=np.random.default_rng(seed);users=rng.permutation(sorted(set(r[1] for r in ob)))
    fit_users=set(map(int,users[:15]));held_users=set(map(int,users[15:]));fit=[x for x in ob if x[1] in fit_users];held=[x for x in ob if x[1] in held_users]
    mean=np.stack([x[3] for x in fit]).mean(0);sd=np.maximum(np.stack([x[3] for x in fit]).std(0),1e-6)
    lay=Layout();chart=LocalPhaseChart.gaussian(lay,8,seed+7,bandwidth=np.sqrt(8.));base=HarmonicCode(lay,tuple(np.tile([1./np.sqrt(d//2),0.],d//2).astype(np.float32) for d in lay.roles))
    def encode(row):
        c=base
        for i,r in enumerate(ROLES):c=chart.orient(c,((row[3]-mean)/sd)[i],(r,))
        return c
    b=CountingBank(8,lay,capacity=len(fit),seed=seed)
    for i,r in enumerate(fit):
        c=encode(r);z=i%b.zones;a=b.plan(c,[float(k==z) for k in range(b.zones)],[0.]*b.zones,[.5]*4,1)
        assert b.acquire(r[0],c,a,Event(c.fingerprint,i+1,z,1,1,.95,True))
    pin=b.fingerprint();cases=[(encode(r),.6,2,{}) for r in held];out=evaluate(b,cases,(0,1,2),'real_HAPT_actor_held');assert b.fingerprint()==pin
    out.update(bank_unchanged=True,source_sha=HAPT_SHA,fit_participants=sorted(fit_users),held_participants=sorted(held_users),held_windows=len(held),fit_windows=len(fit));return out


def main():
    p=argparse.ArgumentParser();p.add_argument('--queries',type=int,default=18);p.add_argument('--hapt',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    r=dict(scope='detached exact full/mixed C reading; same source pages/geometry/ZAP, direct progressive strongest baseline, each storage format separately resident under same cap. Setup, score, qualification, integer promotion and logical source payload separately charged; not physical/I/O claim.',
           panels=[synthetic(s,w,n,m,a.queries) for s,w,n,m in ((78501,256,512,(0,1,2)),(78507,512,2048,(0,1,2)),(78509,256,4096,(0,1,2)),(78511,512,1024,(1,0)))])
    if a.hapt:r['panels'].append(hapt(a.hapt))
    data=json.dumps(r,indent=2,sort_keys=True);a.output.write_text(data+'\n');print(data)

if __name__=='__main__':main()
