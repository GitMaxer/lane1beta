import json,statistics as st
from pathlib import Path
from collections import Counter
from experiments.knowledge_core_unification.hkb.contract import require,encode
from source32 import law_params
from model32 import ARMS
def load(p):return json.loads(Path(p).read_text())
def med(v):return st.median(list(v))
def metrics(rows,arm):
 eligible=[r for r in rows if not r['adversarial']]
 return dict(n=len(eligible),expected=sum(r['expected_type'] is not None for r in eligible),correct=sum(r['eval'][arm]['correct'] for r in eligible),false=sum(r['eval'][arm]['false'] for r in eligible),status=dict(Counter(r['results'][arm]['status'] for r in eligible)),median_score_us=med(r['score_ns'][arm]/1e3 for r in eligible),supported=sum(r['results'][arm].get('residual') is not None and r['results'][arm]['residual']['costs'] is not None for r in eligible))
def aggregate(worlds):
 initial=[r for w in worlds for r in w['phases'][0]['rows']];allrows=[r for w in worlds for p in w['phases'] for r in p['rows']];ph=[(w,p) for w in worlds for p in w['phases']]
 primary={arm:metrics(initial,arm) for arm in ARMS}
 variant={k:{a:metrics([r for r in initial if r['variant']==k],a) for a in ARMS} for k in sorted(set(r['variant'] for r in initial if not r['adversarial']))}
 byworld={str(w['seed']):{a:metrics(w['phases'][0]['rows'],a) for a in ARMS} for w in worlds}
 bytype={str(t):{a:metrics([r for r in initial if r['expected_type']==t],a) for a in ARMS} for t in range(3)}
 adv=[r for r in initial if r['adversarial']];adversarial={a:dict(proposed=sum(r['results'][a]['preferred'] is not None for r in adv),latent_correct=sum(r['eval'][a]['correct'] for r in adv),latent_false=sum(r['eval'][a]['false'] for r in adv),n=len(adv)) for a in ARMS}
 lifecycle={p:{a:dict(n=len(rr),preference=sum(r['results'][a]['preferred'] is not None for r in rr),source_status=dict(Counter(r['source_status'] for r in rr))) for a in ARMS} for p in sorted(set(x['phase'] for w,x in ph if x['phase']!='initial')) for rr in [[r for w,x in ph if x['phase']==p for r in x['rows']]]}
 updates={w['mode']:dict(n=len(w['phases'])-1,median_sync_ms=med(p['local_sync_ns']/1e6 for p in w['phases'] if p['local_sync_ns'] is not None),median_commit_ms=med(p['source_commit_ns']/1e6 for p in w['phases'] if p['source_commit_ns'] is not None),all_external_once=all(not p['delta']['source_replayed'] for p in w['phases'] if p['delta'] is not None)) for w in worlds}
 return dict(held_worlds=len(worlds),initial_n=len(initial),strict_initial_n=sum(not r['adversarial'] for r in initial),adversarial_n=len(adv),all_current_proof_rows=len(allrows),all_exact_score_comparisons=len(allrows)*len(ARMS),primary=primary,variant=variant,byworld=byworld,bytype=bytype,adversarial=adversarial,lifecycle=lifecycle,updates=updates,initial_exact_source_path_ambiguous_count2=sum(r['path_result']['status']=='ambiguous_paths' and r['path_result']['count']==2 for r in initial),initial_median_path_prep_ms=med(r['path_prep_ns']/1e6 for r in initial),initial_median_packed_graph_prep_ms=med((r['packed_graph_ns']+r['packed_prep_ns'])/1e6 for r in initial),initial_median_receiver_ms=med(r['receiver_ns']/1e6 for r in initial),all_median_wire_B=med(r['wire_B'] for r in allrows),all_max_wire_B=max(r['wire_B'] for r in allrows),source_support_mask=[r['trace'] for r in initial if r['trace']])
if __name__=='__main__':
 worlds=[load(p) for p in sorted(Path('.').glob('world-804*.json'))];require(len(worlds)==3 and all(w['phases'][-1]['phase']=='same_cas_aba' for w in worlds),'all complete held worlds required');a=aggregate(worlds);policy=load('theta_bridge.json');original=load('ORIGINAL-theta_bridge.json');require(policy['policy_sha']==original['policy_sha'] and policy['policy']==original['policy'],'frozen fit policy changed')
 old=load('ORIGINAL-world-80421.json');cur=next(w for w in worlds if w['seed']==80421);n=0
 for p,q in zip(old['phases'],cur['phases']):
  require(p['phase']==q['phase'],'replay phase mismatch')
  for r,s in zip(p['rows'],q['rows']):
   require(r['i']==s['i'] and r['frame_sha']==s['frame_sha'] and r['results']==s['results'],'original completed held full proof replay mismatch');n+=1
 models=policy['policy']['models'];sizes={arm:dict(coefficients=tuple(m['parameter_count'] for m in ms),wire_B=len(encode(ms)),rank_ratios=tuple(m.get('rank_ratio') for m in ms),cross_rank_ratios=tuple(m.get('cross_rank_ratio') for m in ms)) for arm,ms in models.items()}
 structural=[]
 for t,m in enumerate(models['sparse']):
  p,q,_,_=law_params(t);correct=sum(set(x['blocks'])==({p[i],q[i]} if t==2 else {p[i]}) for i,x in enumerate(m['parts']));structural.append(dict(type=t,hidden_support_exact=correct,total=8,block_counts=tuple(len(x['blocks']) for x in m['parts'])))
 out=dict(policy_sha=policy['policy_sha'],fit_total_ns=policy['fit_total_ns'],calibration=policy['policy']['calibration'],model_sizes=sizes,structural=structural,original_full_proof_replay=n,held=a,fit_lifecycle=load('fit-lifecycle.json'))
 Path('aggregate.json').write_text(json.dumps(out,indent=1,sort_keys=True));print(json.dumps(dict(policy_sha=out['policy_sha'],replay_rows=n,initial_n=a['initial_n'],strict_n=a['strict_initial_n'],adversarial_n=a['adversarial_n'],proof_rows=a['all_current_proof_rows'],all_exact_score_comparisons=a['all_exact_score_comparisons'],primary=a['primary'],adversarial=a['adversarial'],initial_median_path_prep_ms=a['initial_median_path_prep_ms'],initial_median_receiver_ms=a['initial_median_receiver_ms'],all_median_wire_B=a['all_median_wire_B'],structural=structural),indent=1))
