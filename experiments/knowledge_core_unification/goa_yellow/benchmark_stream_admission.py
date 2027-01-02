"""Exact GY26 opt-in stream mode calibration; no GraphView monkeypatch."""
import argparse,gc,json,os,resource,subprocess,sys,time,tracemalloc,random
from pathlib import Path
SEED=581137
CASES=((16,'source_rich',1),(128,'source_rich',1),(128,'source_rich',8192),(128,'functional_pair',8192),(8,'source_rich',65536),(4096,'source_rich',1),(4096,'functional_pair',1))
def stamp():return time.process_time_ns(),time.perf_counter_ns()
def diff(t):return dict(cpu_ns=time.process_time_ns()-t[0],wall_ns=time.perf_counter_ns()-t[1])
def peakrss():return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

def worker(package_root,reference,job):
 sys.path.insert(0,str(package_root));os.environ['GOA_HKB_CORE_PATH']=str(reference);t=stamp()
 from experiments.knowledge_core_unification.goa_yellow.cognitive_menu import dispatch,LargeCardinalityIntent
 from experiments.knowledge_core_unification.goa_yellow.test_grouped_fact_masks import load_actual
 from experiments.knowledge_core_unification.goa_yellow.benchmark_large_cardinality_admission import fixture
 from experiments.knowledge_core_unification.goa_yellow.hkb_direct import bind_hkb_read
 imported=diff(t);t=stamp();h,o,R,B,e,v=load_actual();binding=bind_hkb_read(h.read);w,q,spec=fixture(h,R,job['n'],job['family'],SEED);del spec
 # Identical former diagnostic fixture transformation, without importing
 # stream helper before the actual first call.
 p=('α😀e\u0301\n\\"\t'*(job['prefix']//8+2))[:job['prefix']];rename=lambda x:p+x
 w=h.Map({rename(k):rename(v) for k,v in w.entities.items()},tuple(h.Role(rename(r.name),rename(r.domain),rename(r.target),r.functional) for r in w.roles),tuple(h.Fact(rename(f.key),rename(f.scope),rename(f.subject),rename(f.role),rename(f.obj),rename(f.source)) for f in w.facts))
 q=R(rename(q.owner),w.version,rename(q.context),tuple(rename(x) for x in q.roles),q.depth,subjects=tuple(rename(x) for x in q.subjects),expected_scope_version=w.scope_versions[rename(q.context)],domain_dispatch=q.domain_dispatch)
 intent=LargeCardinalityIntent(q,job['n'],digest_mode=job['mode']);cap=job['n']*10000;setup=diff(t)
 module='experiments.knowledge_core_unification.goa_yellow.view_digest_stream';assert module not in sys.modules
 def run():return dispatch(w,intent,budget=cap,hkb_binding=binding)
 def outcome(r):
  assert r.independently_certified and r.result.independently_optimal and not r.execution_permitted
  return dict(cert=True,count=r.result.cardinality,work=r.charged,digest=r.view_digest)
 gc.collect();out=dict(**job,import_time=imported,setup_time=setup)
 if job['measurement']=='cpu':
  baseline=peakrss();times=[];observed=None
  for i in range(4):
   gc.collect();start=stamp();r=run();dt=diff(start);dt['peak_rss_kib']=peakrss();times.append(dt);o=outcome(r);assert observed is None or o==observed;observed=o
   if i<3:del r
  out.update(times=times,baseline_peak_rss_kib=baseline)
 else:
  tracemalloc.start();baseline=tracemalloc.get_traced_memory()[0];tracemalloc.reset_peak();r=run();now,peak=tracemalloc.get_traced_memory();tracemalloc.stop();observed=outcome(r)
  out.update(python_peak_bytes=max(0,peak-baseline),python_retained_bytes=max(0,now-baseline))
 assert (module in sys.modules)==(job['mode']=='streaming')
 other=LargeCardinalityIntent(q,job['n'],digest_mode='legacy' if job['mode']=='streaming' else 'streaming');expected=dispatch(w,other,budget=cap,hkb_binding=binding);assert r==expected
 out.update(outcome=observed,full_result_parity=True,lazy_import_exact=True);return out

def main():
 p=argparse.ArgumentParser();p.add_argument('--package-root',required=True,type=Path);p.add_argument('--reference',required=True,type=Path);p.add_argument('--output',type=Path);p.add_argument('--worker');a=p.parse_args()
 if a.worker:print(json.dumps(worker(a.package_root,a.reference,json.loads(a.worker)),separators=(',',':')));return
 if not a.output:p.error('--output required')
 jobs=[]
 for n,f,prefix in CASES:
  for mode in ('legacy','streaming'):
   case=dict(n=n,family=f,prefix=prefix,mode=mode)
   for i in range(2):jobs.append(dict(**case,measurement='cpu',rep=i))
   jobs.append(dict(**case,measurement='python_alloc',rep=0))
 random.Random(581141).shuffle(jobs);rows=[]
 for i,job in enumerate(jobs):
  cp=subprocess.run([sys.executable,str(Path(__file__).resolve()),'--package-root',str(a.package_root.resolve()),'--reference',str(a.reference.resolve()),'--worker',json.dumps(job,separators=(',',':'))],capture_output=True,text=True,check=True,timeout=240);r=json.loads(cp.stdout);rows.append(r)
  print(i+1,len(jobs),job['n'],job['family'],job['prefix'],job['mode'],job['measurement'],flush=True)
 groups={}
 for r in rows:
  k=(r['n'],r['family'],r['prefix']);assert groups.setdefault(k,r['outcome'])==r['outcome']
 a.output.write_text(json.dumps(rows,separators=(',',':')))
if __name__=='__main__':main()
