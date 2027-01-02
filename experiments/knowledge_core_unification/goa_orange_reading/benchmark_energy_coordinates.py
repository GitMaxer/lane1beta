"""R13 source-only top energy vs fixed stride, same exact indexed byte cap."""
import argparse,json,statistics,time,tracemalloc
from pathlib import Path
import numpy as np
from . import benchmark_hybrid_screen as src
from .fixtures import activation,records
from .residual_screen import ResidualScreenSession
from .reading import LocalReadingSession
from .benchmark_multi_screen import CountingBank
from ziwago.memory.native_knowledge_core import Event,HarmonicCode,Layout

def evaluate(bank,cases,active,label,measure_peak=True):
 n=len(bank.pages);budget=n*(bank.layout.width*8+72)+bank.layout.width*2;first=cases[0][0];fa=activation(bank,first);out={};truth={}
 # Establish exact baseline once at all/changing scopes, outside prepared setup.
 d=LocalReadingSession(bank)
 for scope in ('all','changing'):
  for j,(c,t,k,kw) in enumerate(cases):
   a=activation(bank,c)
   if scope=='changing':
    sel=np.random.default_rng(j+222).choice(bank.zones,bank.zones//2,replace=False);a=bank.plan(c,[float(i in sel) for i in range(bank.zones)],[0.]*bank.zones,[.5]*4,bank.zones)
   v=d.read(c,a,active=active,threshold=t,limit=k,**kw);d.qualify_result(v,activation=a);truth[(scope,j)]=records(v)
 del d,v
 for count in (8,16,32,64):
  result={}
  for policy in (('stride','energy') if count%16 else ('energy','stride')):
   def prepare():
    s=ResidualScreenSession(bank,max_prepared_bytes=budget);p=tuple(s.prepare_role(i,first,fa,storage='fp32',packing='slab') for i in active);r=s.prepare_residual(first,fa,coordinates=count,active=active,selection_policy=policy)
    return s,p,r
   tracemalloc.start();probe=prepare();_,setup_peak=tracemalloc.get_traced_memory();tracemalloc.stop();del probe
   before=bank.calls;st=time.perf_counter_ns();ct=time.process_time_ns();s,p,r=prepare();setup_cpu=(time.process_time_ns()-ct)/1e6;setup=(time.perf_counter_ns()-st)/1e6
   energy=[1.-float(np.sum(b.residual64**2)/max(np.sum(b.norm64**2),1e-300)) for b in r.blocks]
   row=dict(policy=policy,count=count,retained=s.prepared_bytes,build_source=sum(x.build_source_bytes for x in p)+r.build_source_bytes,index_bytes=sum(x.index_bytes for x in r.blocks),selected_energy_fraction=energy,coordinates=[x.coords.tolist() for x in r.blocks],setup_ms=setup,setup_cpu_ms=setup_cpu,setup_peak=setup_peak,setup_authority=bank.calls-before,scopes={})
   for scope in ('all','changing'):
    stats=dict(score_ms=[],score_cpu_ms=[],qualify_ms=[],exact=0,local=0,promotion=0,matrix_calls=0,query_gather_bytes=0,query_index_bytes=0,source_payload=0,source_hash=0,qualifier_hash=0,score_authority=0,qualifier_authority=0,exact_rows=0,pair_reads=0,query_interactions=0,max_residual=0.,candidate_upper_peak=0)
    for j,(c,t,k,kw) in enumerate(cases):
     a=activation(bank,c)
     if scope=='changing':
      sel=np.random.default_rng(j+222).choice(bank.zones,bank.zones//2,replace=False);a=bank.plan(c,[float(i in sel) for i in range(bank.zones)],[0.]*bank.zones,[.5]*4,bank.zones)
     before=bank.calls;st=time.perf_counter_ns();ct=time.process_time_ns();x=s.read_residual_C(p,r,c,a,threshold=t,limit=k,**kw);stats['score_cpu_ms'].append((time.process_time_ns()-ct)/1e6);stats['score_ms'].append((time.perf_counter_ns()-st)/1e6);stats['score_authority']+=bank.calls-before;v=x.receipt
     stats['local']+=x.stats.local_matrix_bytes_read;stats['promotion']+=x.stats.promotion_bytes_total;stats['matrix_calls']+=x.stats.matrix_calls;stats['query_gather_bytes']+=x.stats.query_gather_bytes;stats['query_index_bytes']+=x.stats.query_index_bytes
     stats['source_payload']+=v.counts.payload_bytes_read;stats['source_hash']+=v.counts.source_fingerprint_bytes;stats['qualifier_hash']+=sum(h.page.payload.nbytes for h in v.hits);stats['query_interactions']+=v.counts.query_interactions;stats['pair_reads']+=v.counts.interaction_blocks_read
     stats['exact_rows']+=x.stats.pages_exact_roles;stats['max_residual']=max(stats['max_residual'],x.stats.max_residual_radius);stats['candidate_upper_peak']=max(stats['candidate_upper_peak'],x.stats.candidate_upper_bytes)
     before=bank.calls;st=time.perf_counter_ns();s.qualify_result(v,activation=a);stats['qualify_ms'].append((time.perf_counter_ns()-st)/1e6);stats['qualifier_authority']+=bank.calls-before
     assert records(v)==truth[(scope,j)];stats['exact']+=1
    for k in ('score_ms','score_cpu_ms','qualify_ms'):
     stats['median_'+k]=statistics.median(stats[k]);stats['mean_'+k]=statistics.mean(stats.pop(k))
    stats['one_off_score_and_setup_ms']=setup+stats['median_score_ms'];stats['one_off_cpu_ms']=setup_cpu+stats['median_score_cpu_ms'];stats['logical_score_byte_proxy']=stats['source_payload']+stats['local']+2*stats['promotion']+stats['query_gather_bytes'];row['scopes'][scope]=stats
   c,t,k,kw=cases[0];a=activation(bank,c);tracemalloc.start();x=s.read_residual_C(p,r,c,a,threshold=t,limit=k,**kw);_,peak=tracemalloc.get_traced_memory();tracemalloc.stop();row['query_allocation_peak_example']=peak;result[policy]=row;del s,p,r,x,v
  a,b=result['stride'],result['energy'];assert(a['retained'],a['build_source'],a['index_bytes'])==(b['retained'],b['build_source'],b['index_bytes'])
  for scope in ('all','changing'):
   x,y=a['scopes'][scope],b['scopes'][scope]
   for key in ('local','promotion','query_gather_bytes','query_index_bytes','matrix_calls','source_hash','qualifier_hash','query_interactions'):assert x[key]==y[key]
  out[str(count)]=result
 return dict(label=label,pages=n,width=bank.layout.width,active=active,cap=budget,queries=len(cases),models=out)

def anisotropic(seed=554,n=512,queries=16):
 rng=np.random.default_rng(seed);lay=Layout();b=CountingBank(8,lay,capacity=n,seed=seed)
 for i in range(n):
  z=i%8;v=[]
  for j,d in enumerate(lay.roles):
   x=rng.normal(size=d)*.04;off=(z//4)*(d//2);x[off:off+4]+=rng.normal(size=4);v.append(x)
  c=HarmonicCode.from_fields(lay,v);a=b.plan(c,[float(k==z) for k in range(8)],[0.]*8,[.5]*4,1);assert b.acquire(f'a{i}',c,a,Event(c.fingerprint,i+1,z,1,1,.95,True))
 pin=b.fingerprint();pages=b.pages;cases=[]
 for j in range(queries):
  if j%4!=3:
   p=pages[int(rng.integers(0,n))];c=HarmonicCode.from_fields(lay,[v+rng.normal(0,.08,size=len(v))for v in p.code.fields]);t=.2
  else:
   v=[]
   for d in lay.roles:
    x=rng.normal(size=d)*.04;x[-4:]+=rng.normal(size=4);v.append(x)
   c=HarmonicCode.from_fields(lay,v);t=.55
  cases.append((c,t,2,{}))
 out=evaluate(b,cases,(0,1,2),'anisotropic_zone_shift');assert b.fingerprint()==pin;out['bank_unchanged']=True;return out

def main():
 p=argparse.ArgumentParser();p.add_argument('--hapt',type=Path);p.add_argument('--output',type=Path,required=True);p.add_argument('--queries',type=int,default=12);a=p.parse_args()
 src.evaluate=evaluate
 panels=[src.synthetic(seed,w,n,active,a.queries) for seed,w,n,active in [(78501,256,512,(0,1,2)),(78507,512,2048,(0,1,2)),(78509,256,4096,(0,1,2))]]
 panels.append(anisotropic())
 if a.hapt:panels.append(src.hapt(a.hapt))
 a.output.write_text(json.dumps(dict(scope='same exact native source, FIT-only global authorized source coordinate energy vs fixed stride, equal actual retained and indexed array bytes; source query gathers charged, separate sequential timing with process CPU; changing scopes and anisotropic support shift controls',panels=panels),indent=2)+'\n')

if __name__=='__main__':main()
