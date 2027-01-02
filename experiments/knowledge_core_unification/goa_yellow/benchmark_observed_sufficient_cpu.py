"""Simple-query CPU calibration, same explicit objective modes; static contextual."""
import argparse,gc,hashlib,importlib.util,json,random,subprocess,sys,time
from pathlib import Path
CASES=('author_B','generated_0','generated_64');MODES=('slot','view','legacy','catalog','cold_complete')
def stamp():return time.process_time_ns(),time.perf_counter_ns()
def diff(t):return dict(cpu_ns=time.process_time_ns()-t[0],wall_ns=time.perf_counter_ns()-t[1])

def worker(package_root,reference,job):
 sys.path.insert(0,str(package_root));t=stamp()
 from experiments.knowledge_core_unification.goa_yellow.observed_sufficient import ObservedSufficientTask,read_observed_sufficient,OBJECTIVE
 from experiments.knowledge_core_unification.goa_yellow.proofs import Query
 from experiments.knowledge_core_unification.goa_yellow.hkb_direct import bind_hkb_read
 from experiments.knowledge_core_unification.goa_yellow.law_catalog import caller_catalog_pin
 imported=diff(t);t=stamp();core=reference/'hkb/core.py';spec=importlib.util.spec_from_file_location('goa_observed_cpu_actual',core);h=importlib.util.module_from_spec(spec);sys.modules[spec.name]=h;spec.loader.exec_module(h);binding=bind_hkb_read(h.read)
 if job['case']=='author_B':
  raw=(reference/'examples/chess.json').read_bytes();assert hashlib.sha256(raw).hexdigest()=='43025976498c30c432750430b541443b98abcec86aefb27aeb11c0ccf22703cc';bundle=json.loads(raw);w=h.Map.load(bundle['map']);laws=(h.Law.load(bundle['laws'][0]),);q0=bundle['queries'][1];scope=q0['scope'];q=Query(q0['subject'],q0['head'])
 else:
  junk=int(job['case'].split('_')[1]);rng=random.Random(921139*17+junk);values=list('bcd');rng.shuffle(values);b,c,d=values;entities={x:'T' for x in 'abcdz'}
  roles=[h.Role('head','T','T',True),h.Role('step','T','T',False),h.Role('other','T','T',False),h.Role('leaf','T','T',False),h.Role('dep','T','T',False)]
  laws=[h.Law('main',('step',),'head')];facts=[h.Fact('scope_exists','C','z','step','z','outside'),h.Fact('direct1','C','a','head',b,'s1'),h.Fact('direct2','C','a','head',b,'s2'),h.Fact('path','C','a','step',b,'s3')]
  for i in range(junk):name=f'junk{i:03d}';roles.append(h.Role(name,'T','T',False));laws.append(h.Law(name,('step',),name))
  w=h.Map(entities,tuple(roles),tuple(facts));laws=tuple(laws);scope='C';q=Query('a','head')
 setup=diff(t);t=stamp();pin,pin_work=caller_catalog_pin(binding,w,laws,owner='observed_sufficient_test',context=scope);task=ObservedSufficientTask(pin,laws,q,OBJECTIVE);pin_time=diff(t)
 prefix='experiments.knowledge_core_unification.goa_yellow.';assert prefix+'logical_orchestration' not in sys.modules and prefix+'samecall_logical_reuse' not in sys.modules and prefix+'cognitive_menu' not in sys.modules
 def run():
  if job['mode']=='cold_complete':
   from experiments.knowledge_core_unification.goa_yellow.logical_orchestration import LogicalTask
   from experiments.knowledge_core_unification.goa_yellow.samecall_logical_reuse import orchestrate_reused
   return orchestrate_reused(binding,w,LogicalTask(pin,laws,q),budget=10000)
  return read_observed_sufficient(binding,w,task,owner=pin.owner,budget=10000,mode=job['mode'])
 gc.collect();start=stamp();r=run();first=diff(start);times=[]
 for _ in range(5):
  del r;gc.collect();start=stamp()
  for i in range(20):r=run()
  dt=diff(start);times.append({k:v/20 for k,v in dt.items()})
 result=read_observed_sufficient(binding,w,task,owner=pin.owner,budget=10000,mode='slot')
 if job['mode']=='cold_complete':assert r.primary_qualified and r.values==result.values;qualified=r.primary_qualified
 else:
  assert r.status==result.status and r.values==result.values and r.observation==result.observation and not r.conditional_attempted
  assert prefix+'logical_orchestration' not in sys.modules and prefix+'samecall_logical_reuse' not in sys.modules and prefix+'cognitive_menu' not in sys.modules;qualified=r.status=='observed_sufficient'
 assert qualified
 return dict(**job,import_time=imported,setup_time=setup,pin_time=pin_time,pin_work=pin_work,first=first,warm_batches=times,work=r.work,status=r.status,values=r.values,conditional_modules_loaded=prefix+'samecall_logical_reuse' in sys.modules)

def main():
 p=argparse.ArgumentParser();p.add_argument('--package-root',required=True,type=Path);p.add_argument('--reference',required=True,type=Path);p.add_argument('--output',type=Path);p.add_argument('--worker');a=p.parse_args()
 if a.worker:print(json.dumps(worker(a.package_root,a.reference,json.loads(a.worker)),separators=(',',':')));return
 if not a.output:p.error('--output required')
 jobs=[dict(case=c,mode=m,rep=i) for c in CASES for m in MODES for i in range(2)];random.Random(921163).shuffle(jobs);rows=[]
 for i,job in enumerate(jobs):
  cp=subprocess.run([sys.executable,str(Path(__file__).resolve()),'--package-root',str(a.package_root.resolve()),'--reference',str(a.reference.resolve()),'--worker',json.dumps(job,separators=(',',':'))],capture_output=True,text=True,check=True,timeout=120);r=json.loads(cp.stdout);rows.append(r);print(i+1,len(jobs),job,flush=True)
 a.output.write_text(json.dumps(rows,ensure_ascii=False,separators=(',',':')))
if __name__=='__main__':main()
