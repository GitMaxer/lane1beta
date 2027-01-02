import argparse,gc,json,os,resource,subprocess,sys,time,tracemalloc,random,contextlib
from pathlib import Path
SEEDS=(751139,751157)
CASES=((128,'source_rich',1),(4096,'functional_pair',1),(128,'source_rich',8192),(128,'functional_pair',8192),(8,'source_rich',65536))

def stamp():return time.process_time_ns(),time.perf_counter_ns()
def diff(t):return dict(cpu_ns=time.process_time_ns()-t[0],wall_ns=time.perf_counter_ns()-t[1])
def peakrss():return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

def imports(package_root,reference):
 sys.path.insert(0,str(package_root));os.environ['GOA_HKB_CORE_PATH']=str(reference)
 from experiments.knowledge_core_unification.goa_yellow.cognitive_menu import dispatch,LargeCardinalityIntent
 from experiments.knowledge_core_unification.goa_yellow.test_grouped_fact_masks import load_actual
 from experiments.knowledge_core_unification.goa_yellow.benchmark_large_cardinality_admission import fixture
 from experiments.knowledge_core_unification.goa_yellow.hkb_direct import bind_hkb_read
 from experiments.knowledge_core_unification.goa_yellow.test_view_digest_stream import rename_fixture
 from experiments.knowledge_core_unification.goa_yellow import view_digest_byte_limit as L
 return dispatch,LargeCardinalityIntent,load_actual,fixture,bind_hkb_read,rename_fixture,L

def setup(package_root,reference,job):
 t=stamp();dispatch,Intent,load_actual,fixture,bind,rename,L=imports(package_root,reference);imported=diff(t);t=stamp();h,o,R,B,e,v=load_actual();binding=bind(h.read);w,q,spec=fixture(h,R,job['n'],job['family'],job['seed']);w,q=rename(h,w,q,job['prefix']);del spec
 return dispatch,Intent,L,h,o,binding,w,q,imported,diff(t)

def manifest(package_root,reference):
 from dataclasses import asdict
 from hashlib import sha256
 from collections import Counter
 from itertools import combinations
 out=[]
 for seed in SEEDS:
  for n,f,prefix in CASES:
   job=dict(seed=seed,n=n,family=f,prefix=prefix);dispatch,Intent,L,h,classify,binding,w,q,_,_=setup(package_root,reference,job);r=dispatch(w,Intent(q,n),budget=n*10000,hkb_binding=binding);assert r.independently_certified
   v=r.query_view;data=json.dumps(asdict(v),ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode('utf-8');assert sha256(data).hexdigest()==r.view_digest and len(data)<=L.MAX_SERIALIZED_VIEW_BYTES
   weights=Counter((x.subject,x.predicate,x.object,x.source) for x in v.edges)
   if f=='source_rich':assert len({x.source for x in v.edges})==n;truth=max(Counter((x.subject,x.predicate,x.object) for x in v.edges).values())
   else:
    reps={}
    for x in v.edges:reps.setdefault((x.subject,x.predicate,x.object,x.source),x.id)
    keys=tuple(reps.values());k=len(keys);p=classify(w,scope=q.context,version=w.version,scope_version=q.expected_scope_version,keys=keys,budget=k+k*(k-1)//2);allowed={frozenset(x) for x in p.compatible};weighted={key:weights[prop] for prop,key in reps.items()}
    truth=max(sum(weighted[x] for x in ids) for z in range(k+1) for ids in combinations(keys,z) if all(frozenset(pair) in allowed for pair in combinations(ids,2)))
   assert truth==r.result.cardinality;out.append(dict(**job,canonical_bytes=len(data),canonical_digest=r.view_digest,count=truth,work=r.charged))
 return out

def worker(package_root,reference,job):
 from dataclasses import asdict
 from hashlib import sha256
 from unittest.mock import patch
 dispatch,Intent,L,h,o,binding,w,q,imported,setup_time=setup(package_root,reference,job);intent=Intent(q,job['n'],digest_mode='streaming',max_serialized_view_bytes=job['byte_cap']);cap=job['n']*10000
 def strong_legacy(view,*,max_serialized_bytes):
  limit=L.validate_serialized_view_byte_limit(max_serialized_bytes)
  # Existing canonical JSON exactly once; check length before hashing. No
  # double digest or deliberately weak extra allocation beyond old contract.
  data=json.dumps(asdict(view),ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode('utf-8')
  if len(data)>limit:raise L.SerializedViewByteLimitExceeded('canonical view serialized UTF-8 byte limit exceeded')
  return L.DigestByteReceipt(sha256(data).hexdigest(),len(data),limit)
 def run():return dispatch(w,intent,budget=cap,hkb_binding=binding)
 def outcome(r):
  assert r.charged==job['work'] and not r.execution_permitted
  if job['byte_cap']>=job['canonical_bytes']:
   assert r.independently_certified and r.result.cardinality==job['count'] and r.view_digest==job['canonical_digest']
  else:
   assert not r.independently_certified and r.reason=='serialized_view_byte_limit' and r.status=='refused'
   assert r.result is r.query_view is r.view_digest is r.audit_receipt is r.view_verification is r.pair_evidence is None
  return dict(cert=r.independently_certified,count=r.result.cardinality if r.result is not None else None,work=r.charged,digest=r.view_digest,status=r.status,reason=r.reason)
 mode=job['mode'];ctx=contextlib.nullcontext() if mode=='bounded' else patch.object(L,'bounded_view_digest',new=strong_legacy)
 gc.collect();out=dict(**job,import_time=imported,setup_time=setup_time)
 with ctx:
  if job['measurement']=='cpu':
   baseline=peakrss();times=[];observed=None
   for i in range(4):
    gc.collect();start=stamp();r=run();dt=diff(start);dt['peak_rss_kib']=peakrss();times.append(dt);o=outcome(r);assert observed is None or o==observed;observed=o
    if i<3:del r
   out.update(times=times,baseline_peak_rss_kib=baseline)
  else:
   tracemalloc.start();baseline=tracemalloc.get_traced_memory()[0];tracemalloc.reset_peak();r=run();now,peak=tracemalloc.get_traced_memory();tracemalloc.stop();observed=outcome(r)
   out.update(python_peak_bytes=max(0,peak-baseline),python_retained_bytes=max(0,now-baseline))
 # Compare complete CognitiveResult with opposite mode only after measured
 # phase: success exact digest/result and refusal exact no partial content.
 other=patch.object(L,'bounded_view_digest',new=strong_legacy) if mode=='bounded' else contextlib.nullcontext()
 with other:expected=run()
 assert r==expected;out.update(outcome=observed,full_result_parity=True);return out

def main():
 p=argparse.ArgumentParser();p.add_argument('--package-root',required=True,type=Path);p.add_argument('--reference',required=True,type=Path);p.add_argument('--manifest',type=Path);p.add_argument('--output',type=Path);p.add_argument('--worker');p.add_argument('--make-manifest',action='store_true');a=p.parse_args()
 if a.worker:print(json.dumps(worker(a.package_root,a.reference,json.loads(a.worker)),separators=(',',':')));return
 if a.make_manifest:
  if not a.manifest:p.error('--manifest required');
  a.manifest.write_text(json.dumps(manifest(a.package_root,a.reference),separators=(',',':')));return
 if not a.output or not a.manifest:p.error('--output and --manifest required')
 jobs=[]
 for c in json.loads(a.manifest.read_text()):
  for name,byte_cap in (('early',64),('one_under',c['canonical_bytes']-1),('exact',c['canonical_bytes'])):
   for mode in ('bounded','legacy_post_check'):
    case=dict(**c,scenario=name,byte_cap=byte_cap,mode=mode)
    for i in range(2):jobs.append(dict(**case,measurement='cpu',rep=i))
    jobs.append(dict(**case,measurement='python_alloc',rep=0))
 random.Random(751163).shuffle(jobs);rows=[]
 for i,job in enumerate(jobs):
  cp=subprocess.run([sys.executable,str(Path(__file__).resolve()),'--package-root',str(a.package_root.resolve()),'--reference',str(a.reference.resolve()),'--worker',json.dumps(job,separators=(',',':'))],capture_output=True,text=True,check=True,timeout=240);r=json.loads(cp.stdout);rows.append(r)
  print(i+1,len(jobs),job['seed'],job['n'],job['family'],job['scenario'],job['mode'],job['measurement'],flush=True)
 groups={}
 for r in rows:
  k=(r['seed'],r['n'],r['family'],r['prefix'],r['scenario']);assert groups.setdefault(k,r['outcome'])==r['outcome']
 a.output.write_text(json.dumps(rows,separators=(',',':')))
if __name__=='__main__':main()
