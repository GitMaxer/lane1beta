"""R15 exact certified canonical threshold before compact interaction screening."""
import argparse,json,statistics,time,tracemalloc
from pathlib import Path
import numpy as np
from . import benchmark_hybrid_screen as src
from .fixtures import activation,records
from .residual_screen import ResidualScreenSession

def evaluate(bank,cases,active,label,measure_peak=True):
 n=len(bank.pages);budget=n*(bank.layout.width*8+72)+bank.layout.width*2;first=cases[0][0];fa=activation(bank,first);count=32 if bank.layout.width==256 else 64
 before=bank.calls;st=time.perf_counter_ns();ct=time.process_time_ns();s=ResidualScreenSession(bank,max_prepared_bytes=budget);p=tuple(s.prepare_role(i,first,fa,storage='fp32',packing='slab') for i in active);role_setup_cpu=(time.process_time_ns()-ct)/1e6;role_setup_ms=(time.perf_counter_ns()-st)/1e6;r=s.prepare_residual(first,fa,coordinates=count,active=active,selection_policy='energy');setup_cpu=(time.process_time_ns()-ct)/1e6;setup=(time.perf_counter_ns()-st)/1e6
 result=dict(label=label,pages=n,width=bank.layout.width,active=active,cap=budget,queries=len(cases),coordinates=count,role_retained=sum(x.logical_bytes for x in p),residual_retained=s.prepared_bytes,role_setup_ms=role_setup_ms,role_setup_cpu=role_setup_cpu,setup_ms=setup,setup_cpu=setup_cpu,setup_authority=bank.calls-before,role_build_source=sum(x.build_source_bytes for x in p),residual_build_source=sum(x.build_source_bytes for x in p)+r.build_source_bytes,regimes={})
 modes=('hybrid_R10','residual_R12','reused_R14','lazy_R15')
 for regime in ('broad_all','high_all','high_changing','very_high_all'):
  fields=dict(score_ms=[],score_cpu_ms=[],qualify_ms=[],exact=0,local=0,promotion=0,matrix_calls=0,query_gather=0,query_indices=0,source_payload=0,source_hash=0,qualifier_hash=0,query_interactions=0,score_authority=0,qualifier_authority=0,canonical_rejected=0,pair_rows=0,pair_gather=0,skipped_query_ops=0,empty_hits=0,exact_rows=0,candidate_upper_peak=0)
  stats={arm:{k:[] if isinstance(v,list) else v for k,v in fields.items()}for arm in modes}
  for j,(c,t,k,kw) in enumerate(cases):
   a=activation(bank,c);threshold=.2 if regime=='broad_all' else .96 if regime=='very_high_all' else .85
   if regime=='high_changing':
    sel=np.random.default_rng(j+222).choice(bank.zones,bank.zones//2,replace=False);a=bank.plan(c,[float(i in sel)for i in range(bank.zones)],[0.]*bank.zones,[.5]*4,bank.zones)
   truth=s.read(c,a,active=active,threshold=threshold,limit=k,**kw);s.qualify_result(truth,activation=a)
   order=modes[j%4:]+modes[:j%4]
   for arm in order:
    z=stats[arm];before=bank.calls;st=time.perf_counter_ns();ct=time.process_time_ns()
    if arm=='hybrid_R10':x=s.read_hybrid_C(p,c,a,threshold=threshold,limit=k,**kw)
    else:x=s.read_residual_C(p,r,c,a,threshold=threshold,limit=k,reuse_query_context=arm!='residual_R12',lazy_pair_threshold=arm=='lazy_R15',**kw)
    z['score_cpu_ms'].append((time.process_time_ns()-ct)/1e6);z['score_ms'].append((time.perf_counter_ns()-st)/1e6);z['score_authority']+=bank.calls-before;v=x.receipt
    z['local']+=x.stats.local_matrix_bytes_read;z['promotion']+=x.stats.promotion_bytes_total;z['matrix_calls']+=x.stats.matrix_calls;z['query_gather']+=getattr(x.stats,'query_gather_bytes',0);z['query_indices']+=getattr(x.stats,'query_index_bytes',0)
    z['source_payload']+=v.counts.payload_bytes_read;z['source_hash']+=v.counts.source_fingerprint_bytes;z['qualifier_hash']+=sum(h.page.payload.nbytes for h in v.hits);z['query_interactions']+=v.counts.query_interactions;z['exact_rows']+=x.stats.pages_exact_roles
    z['canonical_rejected']+=getattr(x.stats,'canonical_threshold_rejected',0);z['pair_rows']+=getattr(x.stats,'interaction_rows_screened',0);z['pair_gather']+=getattr(x.stats,'prepared_pair_gather_bytes',0);z['skipped_query_ops']+=int(v.counts.query_interactions==0);z['empty_hits']+=int(not v.hits);z['candidate_upper_peak']=max(z['candidate_upper_peak'],getattr(x.stats,'candidate_upper_bytes',0))
    before=bank.calls;st=time.perf_counter_ns();s.qualify_result(v,activation=a);z['qualify_ms'].append((time.perf_counter_ns()-st)/1e6);z['qualifier_authority']+=bank.calls-before
    assert records(v)==records(truth);z['exact']+=1
  for arm,z in stats.items():
   for k in ('score_ms','score_cpu_ms','qualify_ms'):
    z['median_'+k]=statistics.median(z[k]);z['mean_'+k]=statistics.mean(z.pop(k))
   z['logical_score_byte_proxy']=z['source_payload']+z['local']+2*z['promotion']+z['query_gather']+z['pair_gather'];z['one_off_score_and_setup_ms']=(role_setup_ms if arm=='hybrid_R10' else setup)+z['median_score_ms']
  result['regimes'][regime]=stats
 return result

def main():
 p=argparse.ArgumentParser();p.add_argument('--hapt',type=Path);p.add_argument('--output',type=Path,required=True);p.add_argument('--queries',type=int,default=12);a=p.parse_args()
 src.evaluate=evaluate
 panels=[src.synthetic(seed,w,n,active,a.queries) for seed,w,n,active in [(78501,256,512,(0,1,2)),(78507,512,2048,(0,1,2)),(78509,256,4096,(0,1,2))]]
 if a.hapt:panels.append(src.hapt(a.hapt))
 a.output.write_text(json.dumps(dict(scope='same owner/current source, same query and exact native direct oracle, canonical hybrid R10 uses only canonical arrays (residual resident but not accessed), R12 eager, R14 reused context, R15 lazy threshold; all same cap, rotating arm order, logical scratch/source/index traffic and actual stock query ops',panels=panels),indent=2)+'\n')

if __name__=='__main__':main()
