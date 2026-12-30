"""Versioned additional evidence-type guard over the exact shared companion.
Never upgrades any earlier refusal; no native authority and no raw adapter.
"""
from qualification_strict import evaluate_strict
from qualification import canonical,sha
import math
def status(x):return 'PASS'if x is True else 'FAIL'if x is False else 'MISSING'
def finite_number(x):return type(x)in (int,float)and math.isfinite(x)and x>=0
def typed_dose(d):
 if type(d)is not dict:return None
 keys=('kind','planned_protocol','lessons','ticks','positions','scored','applied','tolerance','auxiliary')
 if any(d.get(k)is None for k in keys):return None
 if not all(type(d[k])is str and d[k] for k in ('kind','planned_protocol')):return False
 if not all(type(d[k])is int and d[k]>=0 for k in ('lessons','ticks','positions','scored'))or d['scored']>d['positions']:return False
 if not finite_number(d['applied'])or not finite_number(d['tolerance'])or type(d['auxiliary'])is not dict:return False
 for k,v in d['auxiliary'].items():
  if type(k)is not str or not k:return False
  if k=='per_write_matched':
   if v is not True:return False
  elif not finite_number(v):return False
 return True
def conflict_count(a):
 v=a.get('source_conflicts')
 return None if v is None else type(v)is int and v>=0
def typed_rows(rs):
 if not rs:return None
 for r in rs:
  if type(r.get('surface_exact'))is not bool or type(r.get('learned_eos'))is not bool or type(r.get('tick_dose'))is not int or r['tick_dose']<=0:return False
  if r['expected'] is not None and type(r.get('reported_exact'))is not bool:return False
  if r['expected'] is None and r.get('reported_exact') is not None:return False
  if r.get('events') is None:return None
  if type(r['events'])is not list or not r['events'] or not all(type(x)is bool for x in r['events']):return False
  if r.get('direct_ref') is not None and not(type(r['direct_ref'])is str and r['direct_ref'] and type(r.get('source_family'))is str and r['source_family'] and r.get('hidden_teacher')is True):return False
 return True
def cohort_digest(a):
 rs=a.get('post',[]);i=a.get('identity')
 if not rs or type(i)is not dict or i.get('dataset_sha')is None:return None
 return i['dataset_sha']==sha(canonical(sorted((r['source'],r['split'],r['expected'])for r in rs)))
def evaluate_strict_v2(study,*,adapter_verified=False):
 s=evaluate_strict(study,adapter_verified=adapter_verified)
 for c in s['comparisons']:
  t=c['tests']
  for arm in [c['candidate'],*c['controls']]:
   a=study['arms'][arm];p='p13/'+arm+'/'
   t[p+'typed_dose']=status(typed_dose(a.get('dose')))
   t[p+'typed_source_conflict_count']=status(conflict_count(a))
   t[p+'dataset_digest_matches_exact_post_cohort']=status(cohort_digest(a))
   for k in ('pre','post','old_pre','old_post'):t[p+k+'_typed_observations']=status(typed_rows(a.get(k,[])))
  e=study.get('direct_evidence')
  t['p13/direct_pristine_typed_observations']=status(None if e is None else typed_rows(e.get('pristine',[])))
  t['p13/direct_acquired_typed_observations']=status(None if e is None else typed_rows(e.get('acquired',[])))
  if any(v!='PASS'for v in t.values()):c['verdict']='NOT_QUALIFIED'
  c['release_permitted']=False
 s['release_permitted']=False
 return s
