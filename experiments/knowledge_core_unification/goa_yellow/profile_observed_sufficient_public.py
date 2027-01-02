"""Exact cold import/legacy public fingerprint parity for optional intent."""
import argparse,hashlib,importlib.util,json,random,subprocess,sys,time
from dataclasses import asdict
from pathlib import Path
PREFIX='experiments.knowledge_core_unification.goa_yellow.'
def mods():return sorted(x.removeprefix(PREFIX) for x in sys.modules if x.startswith(PREFIX))
def stamp():return time.process_time_ns(),time.perf_counter_ns()
def diff(t):return dict(cpu_ns=time.process_time_ns()-t[0],wall_ns=time.perf_counter_ns()-t[1])
def digest_result(r):return hashlib.sha256(json.dumps(asdict(r),ensure_ascii=False,sort_keys=True,separators=(',',':'),default=str).encode()).hexdigest()

def worker(root,reference,variant):
 sys.path.insert(0,str(root));t=stamp()
 from experiments.knowledge_core_unification.goa_yellow import fast_menu as F
 imported=diff(t);initial=mods();assert 'observed_sufficient' not in initial and 'cognitive_menu' not in initial and 'logical_orchestration' not in initial and 'samecall_logical_reuse' not in initial
 from experiments.knowledge_core_unification.goa_yellow.hkb_direct import bind_hkb_read
 from experiments.knowledge_core_unification.goa_yellow.law_catalog import caller_catalog_pin,issue_law_catalog
 spec=importlib.util.spec_from_file_location('goa_observed_public_profile_hkb',reference/'hkb/core.py');h=importlib.util.module_from_spec(spec);sys.modules[spec.name]=h;spec.loader.exec_module(h);binding=bind_hkb_read(h.read)
 raw=(reference/'examples/chess.json').read_bytes();assert hashlib.sha256(raw).hexdigest()=='43025976498c30c432750430b541443b98abcec86aefb27aeb11c0ccf22703cc';bundle=json.loads(raw);w=h.Map.load(bundle['map']);laws=(h.Law.load(bundle['laws'][0]),);owner='observed_public_profile';qb=bundle['queries'][1];q=F.Query(qb['subject'],qb['head']);scope=qb['scope'];pin,_=caller_catalog_pin(binding,w,laws,owner=owner,context=scope);catalog=issue_law_catalog(binding,w,laws,pin).catalog;assert catalog is not None
 old_intents=(F.ObservationIntent(pin,catalog,F.FactOnlyQuery(q.subject,q.predicate,'observed_fact_only')),F.RelationIntent(owner,w.version,scope,q),F.RelationIntent(owner,w.version,scope,q,laws,mode='hkb_visible'))
 old=[]
 for intent in old_intents:
  r=F.dispatch(w,intent,budget=10000,hkb_binding=binding);old.append(dict(status=r.status,work=r.charged,digest=digest_result(r)))
 after_old=mods();assert 'observed_sufficient' not in after_old and 'cognitive_menu' not in after_old and 'logical_orchestration' not in after_old and 'samecall_logical_reuse' not in after_old
 out=dict(variant=variant,import_time=imported,initial_modules=initial,ordinary_modules=after_old,ordinary_results=old)
 if variant=='optional':
  intent=F.ObservedSufficientTask(pin,laws,q,F.OBSERVED_SUFFICIENT_OBJECTIVE);assert 'observed_sufficient' not in mods()
  t=stamp();r=F.dispatch(w,intent,budget=10000,hkb_binding=binding);observed_time=diff(t);after_obs=mods();assert r.status=='observed_sufficient' and 'observed_sufficient' in after_obs and 'logical_orchestration' not in after_obs and 'samecall_logical_reuse' not in after_obs and 'cognitive_menu' not in after_obs
  qa=bundle['queries'][0];p,_=caller_catalog_pin(binding,w,laws,owner=owner,context=qa['scope']);i=F.ObservedSufficientTask(p,laws,F.Query(qa['subject'],qa['head']),F.OBSERVED_SUFFICIENT_OBJECTIVE);r2=F.dispatch(w,i,budget=10000,hkb_binding=binding);after_missing=mods();assert r2.status=='conditional_derived' and 'samecall_logical_reuse' in after_missing and 'logical_orchestration' in after_missing
  out.update(observed_time=observed_time,observed_modules=after_obs,missing_modules=after_missing,observed_status=r.status,missing_status=r2.status,observed_work=r.charged,missing_work=r2.charged)
 # Deliberately only after cold profile: legacy native fingerprint module may
 # import full menu; this verifies preexisting exact fingerprint unaffected.
 from experiments.knowledge_core_unification.goa_yellow.stock_resource import intent_fingerprint
 out['legacy_relation_fingerprints']=[intent_fingerprint(x) for x in old_intents[1:]]
 if variant=='optional':
  try:intent_fingerprint(intent)
  except ValueError:out['new_stock_unadmitted']=True
  else:raise AssertionError('new objective admitted stock')
 return out

def main():
 p=argparse.ArgumentParser();p.add_argument('--baseline-root',type=Path);p.add_argument('--optional-root',type=Path);p.add_argument('--reference',required=True,type=Path);p.add_argument('--output',type=Path);p.add_argument('--worker-root',type=Path);p.add_argument('--variant');a=p.parse_args()
 if a.worker_root:print(json.dumps(worker(a.worker_root,a.reference,a.variant),separators=(',',':')));return
 assert a.baseline_root and a.optional_root and a.output
 jobs=[(v,r,i) for v,r in (('baseline',a.baseline_root),('optional',a.optional_root)) for i in range(8)];random.Random(941139).shuffle(jobs);rows=[]
 for v,r,i in jobs:
  c=subprocess.run([sys.executable,str(Path(__file__).resolve()),'--worker-root',str(r.resolve()),'--variant',v,'--reference',str(a.reference.resolve())],capture_output=True,text=True,check=True,timeout=120);o=json.loads(c.stdout);o['rep']=i;rows.append(o)
 for r in rows:assert all(r[k]==rows[0][k] for k in ('initial_modules','ordinary_modules','ordinary_results','legacy_relation_fingerprints'))
 a.output.write_text(json.dumps(rows,separators=(',',':')));print('exact initial/ordinary module sets, legacy results/fingerprints parity:',len(rows))
if __name__=='__main__':main()
