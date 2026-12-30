"""Conservative native acquisition qualification, independent of geometry labels.

Input is a normalized, externally audited receipt index (schema.md).
No raw data reconstructed; never promotes on missing evidence.
"""
from __future__ import annotations
import collections,hashlib,json,math
EOS=50256
def req(v,m):
 if not v:raise ValueError(m)
def sha(b):return hashlib.sha256(b).hexdigest()
def digest(s):return isinstance(s,str)and len(s)==64 and all(c in '0123456789abcdef'for c in s)
def canonical(v):return json.dumps(v,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def status(v):return 'PASS'if v is True else 'FAIL'if v is False else 'MISSING'
def checked_row(r):
 """Recompute content/EOS and actual decision availability; normalize source unknown."""
 req(isinstance(r['source'],str)and r['split']in ('train','heldout','negative'),'source/split')
 exp=r['expected'];got=r['decisions'];events=r['events'];req(exp is None or isinstance(exp,list)and exp and exp[-1]==EOS and EOS not in exp[:-1],'expected content+EOS')
 req(isinstance(got,list)and all(type(x)is int and 0<=x<50257 for x in got),'decision IDs')
 req(events is None or isinstance(events,list)and all(type(x)is bool for x in events),'actual event positions')
 req(type(r['learned_eos'])is bool and type(r['tick_dose'])is int and r['tick_dose']>0,'EOS/ticks')
 # Exact output includes native surface verification from independent adapter.
 evidence=r['join'];join=(None if evidence is None else bool(evidence.get('physical') and evidence.get('score') and digest(evidence.get('audit_sha'))))
 first=events[0] if events else None
 full_eventful=(all(events)and len(events)==len(got))if events is not None and events else None
 # Complete response must use actual learned EOS and all committed decisions eventful.
 exact=(None if exp is None else bool(got==exp and r['learned_eos'] and full_eventful is True and r['surface_exact'] is True))
 if r.get('reported_exact')is not None:req(exact==r['reported_exact'],'reported native exact disagrees with recomputed status')
 return dict(r,joined=join,first_eventful=first,all_eventful=full_eventful,first_correct=None if exp is None else bool(first and got and got[0]==exp[0]),continuation_exact=None if exp is None or len(exp)<=2 else bool(got[:-1]==exp[:-1]and full_eventful is True),content_exact=None if exp is None else bool(got[:-1]==exp[:-1] and full_eventful is True and r['learned_eos']),exact=exact,immediate_eos=bool(got and got[0]==EOS),eos_eventful=(bool(r['learned_eos'] and got and got[-1]==EOS and events and events[-1]) if events is not None else None))
def unique_rows(rs):
 z={r['source']:checked_row(r)for r in rs};req(len(z)==len(rs),'duplicate source in panel');return z
def summarize(rs):
 rs=list(rs);t=[r for r in rs if r['expected']is not None];continuation=[r for r in t if r['continuation_exact'] is not None]
 return dict(n=len(rs),target_n=len(t),exact=sum(r['exact']is True for r in t),first_correct=sum(r['first_correct']is True for r in t),first_eventful=sum(r['first_eventful']is True for r in rs),first_availability_missing=sum(r['first_eventful']is None for r in rs),all_eventful=sum(r['all_eventful']is True for r in rs),all_availability_missing=sum(r['all_eventful']is None for r in rs),learned_eos=sum(r['learned_eos']for r in rs),eos_eventful=sum(r['eos_eventful']is True for r in rs),immediate_eos=sum(r['immediate_eos']for r in rs),continuation_n=len(continuation),continuation_exact=sum(r['continuation_exact']for r in continuation),content_exact=sum(r['content_exact']is True for r in t),join_n=sum(r['joined']is True for r in rs),join_missing=sum(r['joined']is None for r in rs),physical_ticks=sum(r['tick_dose']for r in rs))
def matched(pre,post):
 shared=set(pre)&set(post);pairs=[]
 for k in sorted(shared):
  a,b=pre[k],post[k]
  # New supervisor target not present at baseline is incomparable, never count as zero-shot.
  if a['expected'] is None or b['expected'] is None:continue
  req(a['expected']==b['expected']and a['split']==b['split'],'same source must have same target and split')
  pairs.append((a,b))
 gained=[b['source']for a,b in pairs if a['first_eventful']is True and a['exact']is False and b['exact']is True and b['joined']is True and a['joined']is True]
 prior=sorted(k for k,r in pre.items()if r['exact']is True);lost=[a['source']for a,b in pairs if a['exact']is True and b['exact']is not True]; retained=[a['source']for a,b in pairs if a['exact']is True and b['exact']is True]
 return dict(shared=len(shared),target_pairs=len(pairs),strict_behavior_gains=gained,old_correct=prior,old_lost=lost,old_retained=sorted(retained),new_exact_not_old=sorted(b['source']for a,b in pairs if a['exact']is not True and b['exact']is True),prior_missing_after=sorted(k for k,r in pre.items()if r['exact']is True and k not in post))
def direct_gate(pre,post):
 m=matched(pre,post);g=collections.defaultdict(list)
 for r in pre.values():
  # Direct only; every independently held source witness must have distinct family.
  if r.get('direct_ref')is not None and r['split']=='heldout':g[r['direct_ref']].append(r)
 qualified={};blocked={}
 for ref,rs in sorted(g.items()):
  ks=[r['source']for r in rs];families={r.get('source_family')for r in rs}
  # At least two independent held forms, correct source identity, hidden teacher only.
  ok=len(rs)>=2 and None not in families and len(families)==len(rs) and all(r.get('hidden_teacher')is True for r in rs) and all(k in m['strict_behavior_gains'] and r['first_correct']is False and post[k].get('direct_ref')==ref and post[k].get('source_family')==r.get('source_family')and post[k].get('hidden_teacher')is True for k,r in zip(ks,rs)) and len({tuple(r['expected'])for r in rs})==1
  (qualified if ok else blocked)[ref]=ks
 return dict(qualified=qualified,blocked=blocked,refs=len(g),strict_source_gains=m['strict_behavior_gains'])
def pair_metrics(post,pairs):
 if pairs is None:return None
 seen=set();rows=[]
 for p in pairs:
  a,b=p;req(a!=b and a in post and b in post,'actual paired source coverage')
  k=tuple(sorted((a,b)));req(k not in seen,'duplicate contrast pair');seen.add(k)
  x,y=post[a],post[b]
  if x['expected'] is None or y['expected'] is None or x['expected']==y['expected']:continue
  rows.append(dict(keys=list(k),both_exact=x['exact']is True and y['exact']is True,both_first=x['first_correct']is True and y['first_correct']is True,both_eventful=x['first_eventful']is True and y['first_eventful']is True,joined=x['joined']is True and y['joined']is True,distinct_outputs=bool(x['decisions']and y['decisions']and x['decisions'][0]!=y['decisions'][0])))
 return dict(n=len(rows),both_exact=sum(r['both_exact']for r in rows),both_first=sum(r['both_first']for r in rows),both_eventful=sum(r['both_eventful']for r in rows),joined=sum(r['joined']for r in rows),distinct_outputs=sum(r['distinct_outputs']for r in rows),rows=rows)
def arm_index(a):
 pre=unique_rows(a.get('pre',[]));post=unique_rows(a.get('post',[]));old_pre=unique_rows(a.get('old_pre',[]));old_post=unique_rows(a.get('old_post',[]))
 ret=matched(old_pre,old_post)if old_pre else None
 return dict(pre=pre,post=post,old_pre=old_pre,old_post=old_post,summary=dict(pre=summarize(pre.values()),post=summarize(post.values()),held=summarize(r for r in post.values()if r['split']=='heldout'),old_retention=ret,old_post=summarize(old_post.values()),paired_baseline=matched(pre,post)if pre else None,direct=direct_gate(old_pre,old_post)if old_pre and a.get('direct_pristine') else None,role=pair_metrics(post,a.get('role_pairs')),query=pair_metrics(post,a.get('query_pairs')),other_pairs=pair_metrics(post,a.get('other_pairs')),dose=a.get('dose'),source_conflicts=a.get('source_conflicts'),observed_cross_teacher_rows=a.get('observed_cross_teacher_rows'),restored=a.get('restored')))
def comparable(a,b):
 # Same source, hardware, runtime, seed and starting acquired/pristine owner, W, phase.
 # Actual dose/coverage are separate promotion checks, never silently normalized.
 keys=('study','dataset_sha','seed','hardware','runtime','start_owner','start_W','start_tick','phase')
 reasons=[k for k in keys if a.get(k) is None or b.get(k) is None or a[k]!=b[k]]
 return not reasons,reasons
def dose_match(d,e):
 if not isinstance(d,dict)or not isinstance(e,dict):return None
 keys=('kind','lessons','ticks','positions','scored','applied','tolerance','planned_protocol')
 if any(d.get(k)is None or e.get(k)is None for k in keys):return None
 if d.get('auxiliary') is None or e.get('auxiliary') is None:return None
 req(set(d['auxiliary'])==set(e['auxiliary']),'actual auxiliary dose schema')
 if any(v is None for v in list(d['auxiliary'].values())+list(e['auxiliary'].values())):return None
 aux=all(d['auxiliary'][k]==e['auxiliary'][k] for k in d['auxiliary'])
 req(all(type(d[k])in (float,int)and math.isfinite(d[k])and d[k]>=0 for k in ('applied','tolerance')),'valid actual dose')
 req(all(type(e[k])in (float,int)and math.isfinite(e[k])and e[k]>=0 for k in ('applied','tolerance')),'valid actual dose')
 # Tolerance fixed by adapter predeclared protocol, not chosen from outcome.
 return aux and all(d[k]==e[k]for k in ('kind','lessons','ticks','positions','scored','planned_protocol','tolerance'))and abs(d['applied']-e['applied'])<=d['tolerance']
def cohort_match(a,b):
 if not a or not b:return None
 return set(a)==set(b) and all(a[k]['expected']==b[k]['expected'] and a[k]['split']==b[k]['split'] for k in a)
def nondegrade(a,b,fields):return all(a[k]>=b[k]for k in fields)
def compare(study,candidate,controls,idx,control_roles=None,direct_evidence=None,adapter_verified=False):
 raw=study['arms'];a=raw[candidate];A=idx[candidate];s=A['summary'];tests={};deltas={};why={};req(candidate not in controls and len(set(controls))==len(controls),'distinct candidate and controls')
 tests['stock_and_sham_controls']=None if control_roles is None else set(control_roles)==set(controls) and {'stock','sham'}<=set(control_roles.values())
 for name in controls:
  b=raw[name];B=idx[name];t=B['summary'];ok,reason=comparable(a['identity'],b['identity']);why[name]=reason
  tests[name+'/same_context']=ok;tests[name+'/same_scored_source_cohort']=cohort_match(A['post'],B['post'])if ok else None
  tests[name+'/coverage_match']=a.get('coverage_match',{}).get(name)if ok else None
  tests[name+'/actual_dose_match']=dose_match(a.get('dose'),b.get('dose'))if ok else None
  tests[name+'/held_exact_strict_gain']=(s['held']['exact']>t['held']['exact'] if s['held']['target_n']==t['held']['target_n'] and s['held']['target_n']>0 else None)if ok else None
  for k in ('role','query'):
   x,y=s[k],t[k];tests[name+'/'+k+'_both_exact_strict_gain']=(x['both_exact']>y['both_exact'] if x['n']==y['n'] and x['n']>0 and {tuple(p['keys'])for p in x['rows']}=={tuple(p['keys'])for p in y['rows']} else None)if ok and x is not None and y is not None else None
  tests[name+'/availability_first_EOS_non_degrade']=nondegrade(s['post'],t['post'],('first_eventful','all_eventful','learned_eos','eos_eventful','first_correct'))if ok and not any(s['post'][x] or t['post'][x] for x in ('first_availability_missing','all_availability_missing'))else None
  # Fully correct content+EOS already gated by exact; continuation conditional if sequence length>1.
  tests[name+'/continuation_non_degrade']=(s['post']['continuation_exact']>=t['post']['continuation_exact']if s['post']['continuation_n']==t['post']['continuation_n'] and s['post']['continuation_n']>0 else None)if ok else None
  deltas[name]=dict(held_exact=s['held']['exact']-t['held']['exact'],post_exact=s['post']['exact']-t['post']['exact'])if ok and tests[name+'/same_scored_source_cohort'] else None
 # Strong joint gate. One-token+EOS task does not test multi-content continuation: N/A
 # is explicit and prevents generalized core promotion, even if a narrow result is positive.
 tests['complete']=a.get('complete')
 tests['same_owner_restored']=a.get('restored')
 tests['actual_joins_all_post']=s['post']['join_n']==s['post']['n'] if s['post']['n'] and not s['post']['join_missing'] else None
 tests['actual_joins_all_old']=None if not A['old_pre'] or not A['old_post'] else all(r['joined'] is True for r in list(A['old_pre'].values())+list(A['old_post'].values()))
 tests['source_teacher_conflicts_absent']=None if a.get('source_conflicts') is None else a['source_conflicts']==0
 tests['source_teacher_authority_absent']=a.get('teacher_authority_absent')
 r=s['old_retention'];tests['old_instance_retention_exact']=None if r is None or not r['old_correct'] or not A['old_post'] else not r['old_lost'] and not r['prior_missing_after']
 tests['actual_joins_all_pre']=None if not A['pre'] else s['pre']['join_n']==s['pre']['n']
 m=s['paired_baseline'];tests['held_native_behavior_gain']=None if m is None or not m['target_pairs'] else any(A['post'][k]['split']=='heldout'for k in m['strict_behavior_gains'])
 tests['hidden_direct_qualification']=None if direct_evidence is None else bool(direct_evidence['qualified']) and a.get('strict_direct_qualified') is True
 cr=s.get('component_retention');tests['strict_component_retention']=None if cr is None else not cr['lost']
 tests['verified_adapter']=adapter_verified
 tests['independent_seed_replication']=study.get('independent_seed_replication')
 return dict(candidate=candidate,controls=controls,control_roles=control_roles,comparison_context_missing_or_different=why,deltas=deltas,tests={k:status(v)for k,v in tests.items()},verdict='RESEARCH_GATE_PASS'if all(v is True for v in tests.values())else 'NOT_QUALIFIED',release_permitted=False)
def evaluate(study,*,adapter_verified=False):
 req(study.get('schema')=='native-qualification-v1','schema')
 idx={a:arm_index(v)for a,v in study['arms'].items()}
 e=study.get('direct_evidence');direct=None if e is None else direct_gate(unique_rows(e['pristine']),unique_rows(e['acquired']))
 if direct is not None and study.get('direct_acquisition') is not None:req(direct['qualified']==study['direct_acquisition']['qualified'],'direct receipt index disagrees with reported map')
 for v in idx.values():
  v['summary']['component_retention']=None
  if direct is not None and v['old_post']:
   # Compare old-instance intersection and strict direct-ref qualification independently.
   after=direct_gate(unique_rows(e['pristine']),v['old_post']);before=set(direct['qualified']);now=set(after['qualified'])
   v['summary']['component_retention']=dict(retained=sorted(before&now),lost=sorted(before-now),newly_qualified=sorted(now-before),before=len(before),after=len(now),after_qualified_source_keys=after['qualified'])
 return dict(study=study['study'],claim_boundary=study['claim_boundary'],facts={k:v['summary']for k,v in idx.items()},direct_acquisition=direct,comparisons=[compare(study,x['candidate'],x['controls'],idx,x.get('control_roles'),direct,adapter_verified)for x in study['comparisons']],release_permitted=False)
