"""R12 equal source geometry, compact residual bounds vs exact reader controls."""
import argparse,json,statistics,time,tracemalloc
from pathlib import Path
import numpy as np
from . import benchmark_hybrid_screen as src
from .fixtures import activation,records
from .hybrid_screen import HybridScreenSession
from .multi_screen import MultiScreenSession
from .residual_screen import ResidualScreenSession
from .reading import LocalReadingSession

def evaluate(bank,cases,active,label,measure_peak=True):
 n=len(bank.pages);budget=n*(bank.layout.width*8+72);first=cases[0][0];fa=activation(bank,first);out={};truth={}
 for mode,count in [('hybrid',0),('full',0)]+[('residual',k) for k in (8,16,32,64)]:
  def prepare():
   if mode=='full':
    s=MultiScreenSession(bank,max_prepared_bytes=budget);p=s.prepare_C(first,fa,active=active,packing='slab',storage='fp32');return s,p,None,p.logical_bytes,p.build_source_bytes
   if mode=='hybrid':
    s=HybridScreenSession(bank,max_prepared_bytes=budget);p=tuple(s.prepare_role(i,first,fa,packing='slab',storage='fp32') for i in active);return s,p,None,sum(x.logical_bytes for x in p),sum(x.build_source_bytes for x in p)
   s=ResidualScreenSession(bank,max_prepared_bytes=budget);p=tuple(s.prepare_role(i,first,fa,packing='slab',storage='fp32') for i in active);r=s.prepare_residual(first,fa,active=active,coordinates=count)
   return s,p,r,sum(x.logical_bytes for x in p)+r.logical_bytes,sum(x.build_source_bytes for x in p)+r.build_source_bytes
  tracemalloc.start();probe=prepare();_,setup_peak=tracemalloc.get_traced_memory();tracemalloc.stop();del probe
  before=bank.calls;st=time.perf_counter_ns();ct=time.process_time_ns();s,p,r,retained,build=prepare();setup_cpu=(time.process_time_ns()-ct)/1e6;setup=(time.perf_counter_ns()-st)/1e6
  row=dict(mode=mode,coordinates=count,retained=retained,build_source=build,setup_ms=setup,setup_cpu_ms=setup_cpu,setup_peak=setup_peak,setup_authority=bank.calls-before,scopes={})
  d=LocalReadingSession(bank)
  for scope in ('all','changing'):
   stats=dict(score_ms=[],score_cpu_ms=[],direct_ms=[],direct_cpu_ms=[],qualify_ms=[],qualify_cpu_ms=[],direct_qualify_ms=[],exact=0,local=0,promotion=0,matrix_calls=0,source_payload=0,direct_payload=0,source_hash=0,direct_hash=0,qualifier_hash=0,score_authority=0,direct_score_authority=0,qualifier_authority=0,direct_qualifier_authority=0,exact_rows=0,query_interactions=0,direct_interactions=0,pair_reads=0,direct_pair_reads=0,max_residual=0.,candidate_upper_peak=0)
   for j,(c,t,k,kw) in enumerate(cases):
    a=activation(bank,c)
    if scope=='changing':
     sel=np.random.default_rng(j+222).choice(bank.zones,bank.zones//2,replace=False);a=bank.plan(c,[float(i in sel) for i in range(bank.zones)],[0.]*bank.zones,[.5]*4,bank.zones)
    rr={}
    for arm in (('direct','screen') if j%2 else ('screen','direct')):
     before=bank.calls;st=time.perf_counter_ns();ct=time.process_time_ns()
     if arm=='direct':
      v=d.read(c,a,active=active,threshold=t,limit=k,**kw);rr[arm]=v
      stats['direct_cpu_ms'].append((time.process_time_ns()-ct)/1e6);stats['direct_ms'].append((time.perf_counter_ns()-st)/1e6);stats['direct_score_authority']+=bank.calls-before
      stats['direct_payload']+=v.counts.payload_bytes_read;stats['direct_hash']+=v.counts.source_fingerprint_bytes;stats['direct_interactions']+=v.counts.query_interactions;stats['direct_pair_reads']+=v.counts.interaction_blocks_read
     else:
      x=(s.read_screened_C(p,c,a,threshold=t,limit=k,**kw) if mode=='full' else s.read_hybrid_C(p,c,a,threshold=t,limit=k,**kw) if mode=='hybrid' else s.read_residual_C(p,r,c,a,threshold=t,limit=k,**kw));v=x.receipt;rr[arm]=v
      stats['score_cpu_ms'].append((time.process_time_ns()-ct)/1e6);stats['score_ms'].append((time.perf_counter_ns()-st)/1e6);stats['score_authority']+=bank.calls-before
      stats['local']+=x.stats.local_matrix_bytes_read;stats['promotion']+=x.stats.promotion_bytes_total;stats['matrix_calls']+=x.stats.matrix_calls
      stats['source_payload']+=v.counts.payload_bytes_read;stats['source_hash']+=v.counts.source_fingerprint_bytes;stats['qualifier_hash']+=sum(h.page.payload.nbytes for h in v.hits)
      stats['exact_rows']+=(x.stats.pages_exact if mode=='full' else x.stats.pages_exact_roles);stats['query_interactions']+=v.counts.query_interactions;stats['pair_reads']+=v.counts.interaction_blocks_read
      stats['max_residual']=max(stats['max_residual'],getattr(x.stats,'max_residual_radius',0.));stats['candidate_upper_peak']=max(stats['candidate_upper_peak'],getattr(x.stats,'candidate_upper_bytes',0))
     before=bank.calls;st=time.perf_counter_ns();ct=time.process_time_ns()
     if arm=='direct':d.qualify_result(v,activation=a);stats['direct_qualify_ms'].append((time.perf_counter_ns()-st)/1e6);stats['direct_qualifier_authority']+=bank.calls-before
     else:s.qualify_result(v,activation=a);stats['qualify_cpu_ms'].append((time.process_time_ns()-ct)/1e6);stats['qualify_ms'].append((time.perf_counter_ns()-st)/1e6);stats['qualifier_authority']+=bank.calls-before
    key=(scope,j);rec=records(rr['direct']);assert rec==records(rr['screen'])
    if key in truth:assert truth[key]==rec
    else:truth[key]=rec
    stats['exact']+=1
   for k in ('score_ms','score_cpu_ms','direct_ms','direct_cpu_ms','qualify_ms','qualify_cpu_ms','direct_qualify_ms'):
    stats['median_'+k]=statistics.median(stats[k]);stats['mean_'+k]=statistics.mean(stats.pop(k))
   stats['one_off_score_and_setup_ms']=setup+stats['median_score_ms'];delta=stats['mean_direct_cpu_ms']-stats['mean_score_cpu_ms'];stats['cpu_break_even_queries']=setup_cpu/delta if delta>0 else None
   stats['logical_score_byte_proxy']=stats['source_payload']+stats['local']+2*stats['promotion'];row['scopes'][scope]=stats
  c,t,k,kw=cases[0];a=activation(bank,c);tracemalloc.start()
  x=(s.read_screened_C(p,c,a,threshold=t,limit=k,**kw) if mode=='full' else s.read_hybrid_C(p,c,a,threshold=t,limit=k,**kw) if mode=='hybrid' else s.read_residual_C(p,r,c,a,threshold=t,limit=k,**kw));_,peak=tracemalloc.get_traced_memory();tracemalloc.stop();row['query_allocation_peak_example']=peak
  out[mode+'/'+str(count)]=row;del s,p,r,d,x,rr
 return dict(label=label,pages=n,width=bank.layout.width,active=active,cap=budget,queries=len(cases),models=out)

def main():
 p=argparse.ArgumentParser();p.add_argument('--hapt',type=Path);p.add_argument('--output',type=Path,required=True);p.add_argument('--queries',type=int,default=12);p.add_argument('--sample-queries',type=int,default=None,help='optional short allocation recheck per panel');a=p.parse_args()
 src.evaluate=evaluate if a.sample_queries is None else lambda b,c,m,l,measure_peak=True:evaluate(b,c[:a.sample_queries],m,l,measure_peak)
 panels=[src.synthetic(seed,w,n,active,a.queries) for seed,w,n,active in [(78501,256,512,(0,1,2)),(78507,512,2048,(0,1,2)),(78509,256,4096,(0,1,2)),(78511,512,1024,(1,0))]]
 if a.hapt:panels.append(src.hapt(a.hapt))
 a.output.write_text(json.dumps(dict(scope='component exact source native C; all prepared modes slab, FP32 canonical role, fixed deterministic coordinate subset; logical byte proxy is not physical memory-bus traffic; paired alternating direct and prepared wall + process CPU timing',panels=panels),indent=2)+'\n')

if __name__=='__main__':main()
