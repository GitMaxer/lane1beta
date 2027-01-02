"""R14 same prepared owner, paired fragment-local vs call-local query bounds."""
import argparse,json,statistics,time,tracemalloc
from pathlib import Path
import numpy as np
from . import benchmark_hybrid_screen as src
from .fixtures import activation,records
from .residual_screen import ResidualScreenSession

def evaluate(bank,cases,active,label,measure_peak=True):
 n=len(bank.pages);budget=n*(bank.layout.width*8+72)+bank.layout.width*2;first=cases[0][0];fa=activation(bank,first);out={}
 for policy,count in (('stride',16),('energy',32)):
  before=bank.calls;st=time.perf_counter_ns();ct=time.process_time_ns();s=ResidualScreenSession(bank,max_prepared_bytes=budget);p=tuple(s.prepare_role(i,first,fa,storage='fp32',packing='slab') for i in active);r=s.prepare_residual(first,fa,coordinates=count,active=active,selection_policy=policy);setup_cpu=(time.process_time_ns()-ct)/1e6;setup=(time.perf_counter_ns()-st)/1e6
  row=dict(policy=policy,count=count,retained=s.prepared_bytes,build_source=sum(x.build_source_bytes for x in p)+r.build_source_bytes,setup_ms=setup,setup_cpu_ms=setup_cpu,setup_authority=bank.calls-before,scopes={})
  for scope in ('all','alternating','changing'):
   fields=dict(score_ms=[],score_cpu_ms=[],qualify_ms=[],exact=0,local=0,promotion=0,matrix_calls=0,query_gather=0,query_indices=0,context_builds=0,projection_builds=0,context_reuses=0,source_payload=0,source_hash=0,qualifier_hash=0,query_interactions=0,score_authority=0,qualifier_authority=0,candidate_upper_peak=0)
   stats={arm:{k:[] if isinstance(v,list) else v for k,v in fields.items()}for arm in ('fragment','reused')}
   for j,(c,t,k,kw) in enumerate(cases):
    a=activation(bank,c)
    if scope=='alternating':a=bank.plan(c,[float(i%2==j%2)for i in range(bank.zones)],[0.]*bank.zones,[.5]*4,bank.zones)
    elif scope=='changing':
     sel=np.random.default_rng(j+222).choice(bank.zones,bank.zones//2,replace=False);a=bank.plan(c,[float(i in sel)for i in range(bank.zones)],[0.]*bank.zones,[.5]*4,bank.zones)
    records_by={}
    for arm in (('fragment','reused') if j%2 else ('reused','fragment')):
     z=stats[arm];before=bank.calls;st=time.perf_counter_ns();ct=time.process_time_ns();x=s.read_residual_C(p,r,c,a,threshold=t,limit=k,reuse_query_context=arm=='reused',**kw);z['score_cpu_ms'].append((time.process_time_ns()-ct)/1e6);z['score_ms'].append((time.perf_counter_ns()-st)/1e6);z['score_authority']+=bank.calls-before;v=x.receipt
     z['local']+=x.stats.local_matrix_bytes_read;z['promotion']+=x.stats.promotion_bytes_total;z['matrix_calls']+=x.stats.matrix_calls;z['query_gather']+=x.stats.query_gather_bytes;z['query_indices']+=x.stats.query_index_bytes;z['context_builds']+=x.stats.query_context_builds;z['projection_builds']+=x.stats.query_projection_builds;z['context_reuses']+=x.stats.query_context_reuses
     z['source_payload']+=v.counts.payload_bytes_read;z['source_hash']+=v.counts.source_fingerprint_bytes;z['qualifier_hash']+=sum(h.page.payload.nbytes for h in v.hits);z['query_interactions']+=v.counts.query_interactions;z['candidate_upper_peak']=max(z['candidate_upper_peak'],x.stats.candidate_upper_bytes)
     before=bank.calls;st=time.perf_counter_ns();s.qualify_result(v,activation=a);z['qualify_ms'].append((time.perf_counter_ns()-st)/1e6);z['qualifier_authority']+=bank.calls-before;records_by[arm]=records(v)
    assert records_by['fragment']==records_by['reused'];stats['reused']['exact']+=1
   f,g=stats['fragment'],stats['reused']
   for key in ('promotion','matrix_calls','source_payload','source_hash','qualifier_hash','query_interactions','candidate_upper_peak'):assert f[key]==g[key]
   assert f['local']-f['query_indices']==g['local']-g['query_indices']
   paired=[a/b for a,b in zip(f['score_cpu_ms'],g['score_cpu_ms'])];row['median_paired_cpu_ratio_'+scope]=statistics.median(paired)
   for arm,z in stats.items():
    for k in ('score_ms','score_cpu_ms','qualify_ms'):
     z['median_'+k]=statistics.median(z[k]);z['mean_'+k]=statistics.mean(z.pop(k))
    z['logical_score_byte_proxy']=z['source_payload']+z['local']+2*z['promotion']+z['query_gather'];z['one_off_score_and_setup_ms']=setup+z['median_score_ms']
   c,t,k,kw=cases[0];a=activation(bank,c)
   if scope!='all':a=bank.plan(c,[float(i%2==0)for i in range(bank.zones)],[0.]*bank.zones,[.5]*4,bank.zones)
   for arm,z in stats.items():
    tracemalloc.start();x=s.read_residual_C(p,r,c,a,threshold=t,limit=k,reuse_query_context=arm=='reused',**kw);_,peak=tracemalloc.get_traced_memory();tracemalloc.stop();z['query_allocation_peak_example']=peak
   row['scopes'][scope]=stats
  out[policy+'/'+str(count)]=row;del s,p,r,x,v
 return dict(label=label,pages=n,width=bank.layout.width,active=active,cap=budget,queries=len(cases),models=out)

def main():
 p=argparse.ArgumentParser();p.add_argument('--hapt',type=Path);p.add_argument('--output',type=Path,required=True);p.add_argument('--queries',type=int,default=16);a=p.parse_args()
 src.evaluate=evaluate
 panels=[src.synthetic(seed,w,n,active,a.queries) for seed,w,n,active in [(78501,256,512,(0,1,2)),(78507,512,2048,(0,1,2)),(78509,256,4096,(0,1,2)),(78511,512,1024,(1,0))]]
 if a.hapt:panels.append(src.hapt(a.hapt))
 a.output.write_text(json.dumps(dict(scope='same source, actual query, prepared arrays, same owner and live qualifier. Intra-call norm/coordinate gather reuse only across exact selected zone runs, paired alternating wall/CPU; no cross-call cache.',panels=panels),indent=2)+'\n')

if __name__=='__main__':main()
