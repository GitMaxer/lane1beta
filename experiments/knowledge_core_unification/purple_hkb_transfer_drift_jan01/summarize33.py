import json,statistics as st
from collections import Counter
from pathlib import Path
from experiments.knowledge_core_unification.hkb.contract import require
def load(p):return json.loads(Path(p).read_text())
def med(v):return st.median(list(v))
def metrics(rows,arm):
 return dict(n=len(rows),expected=sum(r['expected_type'] is not None for r in rows),correct=sum(r['eval'][arm]['correct'] for r in rows),false=sum(r['eval'][arm]['false'] for r in rows),proposed=sum(r['results'][arm]['preferred'] is not None for r in rows),status=dict(Counter(r['results'][arm]['status'] for r in rows)),median_score_us=med(r['score_ns'][arm]/1e3 for r in rows) if rows else None)
def aggregate(worlds):
 ph=[(w,p) for w in worlds for p in w['phases']];rr=[(w,p,r) for w,p in ph for r in p['rows']];arms=tuple(worlds[0]['phases'][0]['rows'][0]['results']);initial=[r for w,p,r in rr if p['phase']=='initial' and not r['adversarial']];initial_adv=[r for w,p,r in rr if p['phase']=='initial' and r['adversarial']]
 out=dict(worlds=len(worlds),proof_rows=len(rr),initial={a:metrics(initial,a) for a in arms},initial_adversarial={a:metrics(initial_adv,a) for a in arms})
 byphase={}
 for name in sorted(set(p['phase'] for w,p in ph)):
  rows=[r for w,p,r in rr if p['phase']==name];groups=dict(strict=[r for r in rows if not r['adversarial']],related=[r for r in rows if r['relevant'] and not r['adversarial']],unrelated=[r for r in rows if not r['relevant'] and not r['adversarial']],drifted=[r for r in rows if r['drifted'] and not r['adversarial']],adversarial=[r for r in rows if r['adversarial']])
  byphase[name]={g:{a:metrics(rs,a) for a in arms} for g,rs in groups.items()}
 out['byphase']=byphase;out['byworld']={str(w['seed']):{a:metrics([r for r in w['phases'][0]['rows'] if not r['adversarial']],a) for a in arms} for w in worlds}
 out['exemplar_states']=[dict(seed=w['seed'],phase=p['phase'],type=w['drift_type'],entry=next((x for x in p['guard_records'] if x['type']==w['drift_type']),None)) for w,p in ph]
 out['source_updates']={w['mode']:dict(n=len(w['phases'])-1,all_explicit_rebind=all(p['stale_rebind_required'] for p in w['phases'] if p['delta'] is not None),all_external_once=all(not p['delta']['source_replayed'] for p in w['phases'] if p['delta'] is not None),median_commit_ms=med(p['source_commit_ns']/1e6 for p in w['phases'] if p['delta'] is not None),median_bridge_sync_ms=med(p['local_sync_ns']/1e6 for p in w['phases'] if p['delta'] is not None),median_guard_rebind_ms=med(p['guard_rebind_ns']/1e6 for p in w['phases'] if p['delta'] is not None)) for w in worlds}
 out['factor_roster_unchanged_arms']=sum(len({p['source_roster_sha'] for p in w['phases']})==1 for w in worlds);out['factor_numeric_reuse_all']=sum(all(p['delta']['factor']['numeric_reuse'].values()) and p['delta']['factor']['affected']==0 for w,p in ph if p['delta'] is not None)
 out['resource']=dict(median_path_prep_ms=med(r['path_prep_ns']/1e6 for w,p,r in rr),median_receiver_ms=med(r['receiver_ns']/1e6 for w,p,r in rr),median_wire_B=med(r['wire_B'] for w,p,r in rr),max_wire_B=max(r['wire_B'] for w,p,r in rr),median_guard_manifest_B=med(p['guard_manifest_B'] for w,p in ph),median_guard_heap_B=med(p['guard_heap_B'] for w,p in ph))
 return out
if __name__=='__main__':
 worlds=[load(p) for p in sorted(Path('.').glob('world-805*.json'))];require(len(worlds)==3 and all(w['phases'][-1]['phase']=='same_cas_aba' for w in worlds),'all complete fresh drift worlds required')
 out=aggregate(worlds);data=dict(guard_policy=load('guard-policy.json'),held=out,support_revoke=load('guard-support-revoke.json'));Path('aggregate.json').write_text(json.dumps(data,indent=1,sort_keys=True));print(json.dumps(dict(proof_rows=out['proof_rows'],initial={a:out['initial'][a] for a in ('unguarded','absolute','discriminative','pertype_local_permutation')},drift={p:{a:out['byphase'][p]['drifted'][a] for a in ('unguarded','absolute','discriminative')} for p in ('swap_drift','uniform_drift')},coherent_wrong={a:out['byphase']['coherent_wrong_input']['adversarial'][a] for a in ('unguarded','absolute','discriminative')},source_updates=out['source_updates'],resource=out['resource']),indent=1))
