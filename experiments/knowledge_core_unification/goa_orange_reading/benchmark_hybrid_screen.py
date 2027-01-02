"""R10 same-source direct, full prepared and canonical-only hybrid exact C."""
from __future__ import annotations
import argparse,json,statistics,time,tracemalloc
from pathlib import Path
import numpy as np
from .fixtures import make_bank,activation,records
from .reading import LocalReadingSession,LocalPhaseChart
from .multi_screen import MultiScreenSession,_blocks
from .hybrid_screen import HybridScreenSession
from .benchmark_multi_screen import CountingBank
from ziwago.memory.native_knowledge_core import Event,HarmonicCode,Layout,ROLES


def evaluate(bank,cases,active,label,measure_peak=True):
 n=len(bank.pages);ids=_blocks(active);dims=sum(bank.layout.slices[i].stop-bank.layout.slices[i].start for i in ids);budget=n*(dims*8+len(ids)*12)
 results={};truth=[];base_ms=[];base_payload=0;ds=LocalReadingSession(bank)
 for c,t,k,kw in cases:
  a=activation(bank,c);start=time.perf_counter_ns();r=ds.read(c,a,active=active,threshold=t,limit=k,**kw);base_ms.append((time.perf_counter_ns()-start)/1e6);base_payload+=r.counts.payload_bytes_read;truth.append(records(r))
 del ds,r
 first=cases[0][0];full_act=activation(bank,first)
 for mode,storage in (('full','fp32'),('hybrid','fp32'),('full','int16'),('hybrid','int16')):
  def prepare():
   if mode=='full':
    s=MultiScreenSession(bank,max_prepared_bytes=budget);p=s.prepare_C(first,full_act,active=active,storage=storage);retained=p.logical_bytes;build=p.build_source_bytes
   else:
    s=HybridScreenSession(bank,max_prepared_bytes=budget);p=tuple(s.prepare_role(i,first,full_act,storage=storage) for i in active);retained=sum(x.logical_bytes for x in p);build=sum(x.build_source_bytes for x in p)
   return s,p,retained,build
  if measure_peak:
   tracemalloc.start();probe,pp,_,_=prepare();_,setup_peak=tracemalloc.get_traced_memory();tracemalloc.stop();del probe,pp
  else:setup_peak=None
  old=bank.calls;t=time.perf_counter_ns();s,prepared,retained,build=prepare();setup=(time.perf_counter_ns()-t)/1e6;setup_calls=bank.calls-old;assert setup_calls==1
  ds=LocalReadingSession(bank)
  z=dict(mode=mode,storage=storage,prepared_array_bytes=retained,build_source_bytes=build,setup_ms=setup,setup_authority_calls=setup_calls,python_setup_peak_bytes=setup_peak,
         ms=[],dense_ms=[],qualify_ms=[],dense_qualify_ms=[],exact=0,source_bytes=0,local_matrix_bytes=0,promotion_bytes=0,promotion_peak_bytes=0,exact_role_pages=0,exact_complete_pages=0,
         pairs_read=0,query_interactions=0,dense_source_bytes=0,dense_pairs_read=0,dense_query_interactions=0,receipt_digest_bytes=0,qualifier_hash_bytes=0,score_authority_calls=0,qualify_authority_calls=0)
  def read(c,a,t,k,kw):return s.read_screened_C(prepared,c,a,threshold=t,limit=k,**kw) if mode=='full' else s.read_hybrid_C(prepared,c,a,threshold=t,limit=k,**kw)
  for j,(c,t,k,kw) in enumerate(cases):
   a=activation(bank,c);order=('dense','screen')if j%2 else ('screen','dense');rr={}
   for m in order:
    before=bank.calls;start=time.perf_counter_ns()
    if m=='dense':v=ds.read(c,a,active=active,threshold=t,limit=k,**kw);rr[m]=v;z['dense_ms'].append((time.perf_counter_ns()-start)/1e6);z['dense_source_bytes']+=v.counts.payload_bytes_read;z['dense_pairs_read']+=v.counts.interaction_blocks_read;z['dense_query_interactions']+=v.counts.query_interactions
    else:
     x=read(c,a,t,k,kw);z['ms'].append((time.perf_counter_ns()-start)/1e6);rr[m]=x.receipt;z['source_bytes']+=x.receipt.counts.payload_bytes_read
     z['local_matrix_bytes']+=x.stats.local_matrix_bytes_read;z['promotion_bytes']+=x.stats.promotion_bytes_total;z['promotion_peak_bytes']=max(z['promotion_peak_bytes'],x.stats.promotion_peak_bytes);z['pairs_read']+=x.receipt.counts.interaction_blocks_read;z['query_interactions']+=x.receipt.counts.query_interactions
     z['exact_role_pages']+=x.stats.pages_exact if mode=='full' else x.stats.pages_exact_roles;z['exact_complete_pages']+=x.stats.pages_exact if mode=='full' else x.stats.pages_fully_scored
     z['receipt_digest_bytes']+=x.receipt.counts.source_fingerprint_bytes;z['qualifier_hash_bytes']+=sum(h.page.payload.nbytes for h in x.receipt.hits);z['score_authority_calls']+=bank.calls-before
    before=bank.calls;start=time.perf_counter_ns()
    if m=='screen':s.qualify_result(rr[m],activation=a);z['qualify_ms'].append((time.perf_counter_ns()-start)/1e6);z['qualify_authority_calls']+=bank.calls-before
    else:ds.qualify_result(rr[m],activation=a);z['dense_qualify_ms'].append((time.perf_counter_ns()-start)/1e6)
   assert truth[j]==records(rr['dense'])==records(rr['screen']);z['exact']+=1
  for m in ('ms','dense_ms','qualify_ms','dense_qualify_ms'):
   z['median_'+m]=statistics.median(z[m]);z['mean_'+m]=statistics.mean(z.pop(m))
  d=z['mean_dense_ms']-z['mean_ms'];z['break_even_queries']=setup/d if d>0 else None;z['one_off_score_and_setup_ms']=setup+z['median_ms']
  c,t,k,kw=cases[0];a=activation(bank,c);tracemalloc.start();x=read(c,a,t,k,kw);_,peak=tracemalloc.get_traced_memory();tracemalloc.stop();del x;z['python_query_peak_example']=peak
  start=time.perf_counter_ns();r=read(c,a,-1,None,kw);z['exhaustive_ms']=(time.perf_counter_ns()-start)/1e6
  start=time.perf_counter_ns();d=ds.read(c,a,active=active,threshold=-1,limit=None,**kw);z['exhaustive_direct_ms']=(time.perf_counter_ns()-start)/1e6
  assert records(r.receipt)==records(d);assert len(r.receipt.hits)==n
  assert z['score_authority_calls']==0 and z['qualify_authority_calls']==len(cases)
  z['logical_score_byte_proxy']=z['source_bytes']+z['local_matrix_bytes']+2*z['promotion_bytes'];z['logical_score_byte_proxy_vs_direct']=z['logical_score_byte_proxy']/z['dense_source_bytes']
  results[mode+'/'+storage]=z;del prepared,s,ds,r,d,rr
 return dict(label=label,pages=n,width=bank.layout.width,active=active,block_width=dims,page_bytes=bank.page_bytes,same_max_array_budget_bytes=budget,queries=len(cases),
             independent_direct_median_ms=statistics.median(base_ms),independent_direct_payload_bytes=base_payload,models=results)


def synthetic(seed,width,n,active,queries):
 b,rng=make_bank(seed,width,n,8,bank_type=CountingBank);pin=b.fingerprint();pages=b.pages;chart=LocalPhaseChart.gaussian(b.layout,2,seed+7);cases=[]
 for j in range(queries):
  target=pages[int(rng.integers(0,n))];c=HarmonicCode.from_fields(b.layout,[v+rng.normal(0,.15,size=len(v)) for v in target.code.fields]);kw={};t=.2
  if j%5==0:c=HarmonicCode.from_fields(b.layout,[rng.normal(size=d) for d in b.layout.roles]);t=.55
  if j%4==1:
   delta=rng.normal(size=2)*.3;c=chart.orient(c,-delta,('object','context'));kw=dict(chart=chart,delta=delta,phase_roles=('object','context'))
  cases.append((c,t,2,kw))
 out=evaluate(b,cases,active,f'synthetic_{seed}',measure_peak=n==512);assert b.fingerprint()==pin;out['bank_unchanged']=True;return out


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
 out.update(bank_unchanged=True,source_sha=HAPT_SHA,fit_participants=sorted(fit_users),held_participants=sorted(held_users),fit_windows=len(fit),held_windows=len(held));return out


def main():
 p=argparse.ArgumentParser();p.add_argument('--queries',type=int,default=18);p.add_argument('--hapt',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 r=dict(scope='detached exact multi-role C. Same full native geometry, source payload/ZAP, direct progressive vs full prepared vs canonical-only hybrid; same cap ceiling, actual retained and local/source/promotion bytes separate, qualification charged. Logical byte proxy not physical memory traffic.',
        panels=[synthetic(s,w,n,m,a.queries) for s,w,n,m in ((78501,256,512,(0,1,2)),(78507,512,2048,(0,1,2)),(78509,256,4096,(0,1,2)),(78511,512,1024,(1,0)))])
 if a.hapt:r['panels'].append(hapt(a.hapt))
 data=json.dumps(r,indent=2,sort_keys=True);a.output.write_text(data+'\n');print(data)

if __name__=='__main__':main()
