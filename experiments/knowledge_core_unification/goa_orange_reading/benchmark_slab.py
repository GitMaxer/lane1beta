"""R11 same matrices/authority: zone layout vs contiguous selected slabs."""
import argparse,json,statistics,time,tracemalloc
from pathlib import Path
import numpy as np
from . import benchmark_hybrid_screen as src
from .fixtures import activation,records
from .hybrid_screen import HybridScreenSession
from .multi_screen import MultiScreenSession
from .reading import LocalReadingSession

def evaluate(bank,cases,active,label,measure_peak=True):
 pages=bank.pages;n=len(pages);budget=n*(bank.layout.width*8+72);first=cases[0][0];fa=activation(bank,first);out={}
 for mode in ('role','full','hybrid'):
  for storage in ('fp32','int16'):
   def prepare(packing):
    if mode=='full':
     s=MultiScreenSession(bank,max_prepared_bytes=budget);p=s.prepare_C(first,fa,active=active,storage=storage,packing=packing);return s,p,p.logical_bytes,p.build_source_bytes
    s=HybridScreenSession(bank,max_prepared_bytes=budget);p=tuple(s.prepare_role(i,first,fa,storage=storage,packing=packing) for i in active);return s,p,sum(x.logical_bytes for x in p),sum(x.build_source_bytes for x in p)
   truth={};result={}
   for packing in ('zones','slab') if (mode=='role')==(storage=='fp32') else ('slab','zones'):
    tracemalloc.start();probe=prepare(packing);_,setup_peak=tracemalloc.get_traced_memory();tracemalloc.stop();del probe
    before=bank.calls;t=time.perf_counter_ns();s,p,retained,build=prepare(packing);setup_ms=(time.perf_counter_ns()-t)/1e6
    row=dict(retained=retained,build_source=build,setup_ms=setup_ms,setup_peak=setup_peak,setup_authority=bank.calls-before,scopes={})
    for scope in ('all','alternating','changing'):
     stats=dict(score_ms=[],qualify_ms=[],exact=0,local=0,promotion=0,matrix_calls=0,source_payload=0,source_hash=0,qualifier_hash=0,score_authority=0,qualifier_authority=0,selected_pages=0)
     for j,(c,t,k,kw) in enumerate(cases):
      a=activation(bank,c)
      if scope=='alternating':a=bank.plan(c,[float(i%2==j%2) for i in range(bank.zones)],[0.]*bank.zones,[.5]*4,bank.zones)
      elif scope=='changing':
       sel=np.random.default_rng(j+222).choice(bank.zones,bank.zones//2,replace=False);a=bank.plan(c,[float(i in sel) for i in range(bank.zones)],[0.]*bank.zones,[.5]*4,bank.zones)
      before=bank.calls;st=time.perf_counter_ns()
      if mode=='role':
       x=s.read_screened_roles(p,c,a,thresholds=(t,)*len(active),limits=(k,)*len(active),**kw);rr=x.receipts;stats['local']+=x.stats.matrix_bytes_read
      else:
       x=(s.read_screened_C if mode=='full' else s.read_hybrid_C)(p,c,a,threshold=t,limit=k,**kw);rr=(x.receipt,);stats['local']+=x.stats.local_matrix_bytes_read
      stats['score_ms'].append((time.perf_counter_ns()-st)/1e6);stats['score_authority']+=bank.calls-before
      stats['promotion']+=x.stats.promotion_bytes_total;stats['matrix_calls']+=x.stats.matrix_calls
      stats['source_payload']+=sum(r.counts.payload_bytes_read for r in rr);stats['source_hash']+=sum(r.counts.source_fingerprint_bytes for r in rr)
      stats['selected_pages']+=sum(z.zone in a.zones for z in pages)
      stats['qualifier_hash']+=sum(page.payload.nbytes for page in {h.page.key:h.page for r in rr for h in r.hits}.values())
      before=bank.calls;st=time.perf_counter_ns();s.qualify_results(*rr,activation=a);stats['qualify_ms'].append((time.perf_counter_ns()-st)/1e6);stats['qualifier_authority']+=bank.calls-before
      key=(scope,j);rec=tuple(records(r) for r in rr)
      if key not in truth:truth[key]=rec
      else:assert truth[key]==rec;stats['exact']+=1
     for k in ('score_ms','qualify_ms'):
      stats['median_'+k]=statistics.median(stats[k]);stats['mean_'+k]=statistics.mean(stats.pop(k))
     stats['one_off_score_and_setup_ms']=setup_ms+stats['median_score_ms'];row['scopes'][scope]=stats
    result[packing]=row;del s,p,x,rr
   z,slab=result['zones'],result['slab'];assert z['retained']==slab['retained'] and z['build_source']==slab['build_source']
   out[mode+'/'+storage]=result
 return dict(label=label,pages=n,width=bank.layout.width,active=active,cap=budget,queries=len(cases),panel_census_authority_calls=1,models=out)

def main():
 p=argparse.ArgumentParser();p.add_argument('--hapt',type=Path);p.add_argument('--output',type=Path,required=True);p.add_argument('--queries',type=int,default=12);a=p.parse_args()
 src.evaluate=evaluate
 panels=[src.synthetic(seed,w,n,active,a.queries) for seed,w,n,active in [(971,256,512,(0,1,2)),(977,256,4096,(0,1,2))]]
 if a.hapt:panels.append(src.hapt(a.hapt))
 a.output.write_text(json.dumps(dict(scope='component exact source and prepared matrices; actual authority calls, local traffic and temporary setup peak (tracemalloc, not RSS); no concurrent dual packing',panels=panels),indent=2)+'\n')

if __name__=='__main__':main()
