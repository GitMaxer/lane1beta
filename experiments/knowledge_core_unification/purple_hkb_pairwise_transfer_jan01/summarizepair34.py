import json,statistics as st
from collections import Counter
from pathlib import Path
from experiments.knowledge_core_unification.hkb.contract import require
from source32 import law_params
from benchpair34 import ARMS34
def load(p):return json.loads(Path(p).read_text())
def med(v):return st.median(list(v))
def metrics(rows,arm):
 return dict(n=len(rows),expected=sum(r['expected_type'] is not None for r in rows),correct=sum(r['eval'][arm]['correct'] for r in rows),false=sum(r['eval'][arm]['false'] for r in rows),proposed=sum(r['results'][arm]['preferred'] is not None for r in rows),status=dict(Counter(r['results'][arm]['status'] for r in rows)))
def aggregate(worlds):
 ph=[(w,p) for w in worlds for p in w['phases']];rr=[(w,p,r) for w,p in ph for r in p['rows']]
 def model_rows(rows):return {a:metrics(rows,a) for a in ARMS34}
 initial={}
 for roster in ('pair','triple'):
  rr0=[r for w,p,r in rr if p['phase']=='initial' and r['roster']==roster]
  initial[roster]=dict(strict=model_rows([r for r in rr0 if not r['adversarial']]),adversarial=model_rows([r for r in rr0 if r['adversarial']]),path_counts=dict(Counter(str(r['path_result']['count']) if r['path_result'] else 'none' for r in rr0)),partial=model_rows([r for r in rr0 if r['variant']=='partial' and not r['adversarial']]))
 byphase={}
 for name in sorted(set(p['phase'] for w,p in ph)):
  byphase[name]={}
  for roster in ('pair','triple'):
   rows=[r for w,p,r in rr if p['phase']==name and r['roster']==roster];groups=dict(strict=[r for r in rows if not r['adversarial']],related=[r for r in rows if r['relevant'] and not r['adversarial']],unrelated=[r for r in rows if not r['relevant'] and not r['adversarial']],drifted=[r for r in rows if r['drifted'] and not r['adversarial']],adversarial=[r for r in rows if r['adversarial']])
   byphase[name][roster]={k:model_rows(v) for k,v in groups.items()}
 updates={w['mode']:dict(n=len(w['phases'])-1,all_explicit_rebind=all(p['stale_rebind_required'] for p in w['phases'] if p['delta'] is not None),all_external_once=all(not p['delta']['source_replayed'] for p in w['phases'] if p['delta'] is not None),median_commit_ms=med(p['source_commit_ns']/1e6 for p in w['phases'] if p['delta'] is not None),median_sync_ms=med(p['local_sync_ns']/1e6 for p in w['phases'] if p['delta'] is not None),median_rebind_ms=med(p['guard_rebind_ns']/1e6 for p in w['phases'] if p['delta'] is not None)) for w in worlds}
 resource=dict(median_factor_graph_ms=med(r['factor_graph_ns']/1e6 for w,p,r in rr if not r['path_cache_hit']),median_packed_graph_ms=med(r['packed_graph_ns']/1e6 for w,p,r in rr if not r['path_cache_hit']),median_measurement_prep_ms=med(r['path_prep_ns']/1e6 for w,p,r in rr),median_receiver_uncached_ms=med(r['receiver_uncached_ns']/1e6 for w,p,r in rr),median_pairquery_us=med(r['score_ns']['pairquery']/1e3 for w,p,r in rr),median_pair_guard_ms=med(r['score_ns']['pair_guard']/1e6 for w,p,r in rr),median_all3_guard_ms=med(r['score_ns']['all3_global']/1e6 for w,p,r in rr),median_wire_B=med(r['wire_B'] for w,p,r in rr),max_wire_B=max(r['wire_B'] for w,p,r in rr),path_cache_hits=sum(r['path_cache_hit'] for w,p,r in rr),path_cache_entries=sum(p['actual_path_cache_entries'] for w,p in ph),median_pair_checks=med(len(r['pair_guard']['checks']) for w,p,r in rr if r['source_status']=='current'))
 return dict(worlds=len(worlds),proof_rows=len(rr),initial=initial,byphase=byphase,source_updates=updates,resource=resource,factor_roster_unchanged_arms=sum(len({p['source_roster_sha'] for p in w['phases']})==1 for w in worlds),factor_numeric_reuse_all=sum(all(p['delta']['factor']['numeric_reuse'].values()) and p['delta']['factor']['affected']==0 for w,p in ph if p['delta'] is not None))
if __name__=='__main__':
 worlds=[load(p) for p in sorted(Path('.').glob('world-807*.json'))];require(len(worlds)==3 and all(w['phases'][-1]['phase']=='same_cas_aba' for w in worlds),'all complete fresh actual pairwise source held worlds required')
 fit=load('theta_pairwise.json');old=load('ORIGINAL-theta_pairwise.json');require(fit['policy_sha']==old['policy_sha'] and fit['policy']==old['policy'],'timing harness changed fresh fit policy')
 a=aggregate(worlds);structure=[]
 for t,m in enumerate(fit['policy']['models']['sparse']):
  p,q,_,_=law_params(t);same=sum(set(x['blocks'])==({p[i],q[i]} if t==2 else {p[i]}) for i,x in enumerate(m['parts']));structure.append(dict(type=t,hidden_support_exact=same,total=8,coefficients=m['parameter_count']))
 out=dict(fit_policy_sha=fit['policy_sha'],structure=structure,pair_cal=load('pair-cal-policy.json'),held=a,source_support_revoke=load('pair-support-revoke.json'));Path('aggregate.json').write_text(json.dumps(out,indent=1,sort_keys=True));print(json.dumps(dict(proof_rows=a['proof_rows'],initial={k:{'strict':{arm:v['strict'][arm] for arm in ('global_unguarded','all3_global','paired_guard_global','paired_primary','direct_winner_diagnostic','local_pairquery')},'path_counts':v['path_counts']} for k,v in a['initial'].items()},source_updates=a['source_updates'],resource=a['resource'],structure=structure),indent=1))
