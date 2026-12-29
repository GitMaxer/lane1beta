import json,sys,collections,statistics
from pathlib import Path
w=Path(sys.argv[1]);r=list(map(json.loads,(w/'2381-dual-main.jsonl').open()));guard=(w/'2381-dual-guard.log').read_text();assert 'exit 0'in guard and r[-1]['status']=='complete';start=r[0];cases={x['key']:x for x in start['cases']};assert len(cases)==32
panels={m:{z['case']:z for z in r if z['stage']=='free' and z['window_mode']==m}for m in ('stock','routed_single','uniform')};assert all(len(p)==32 for p in panels.values())
pairs=collections.defaultdict(list)
for k,z in cases.items():pairs[z['pair']].append(k)
assert len(pairs)==16 and all(len(v)==2 for v in pairs.values())
rows=[]
for pk,keys in sorted(pairs.items()):
 a,b=sorted(keys,key=lambda k:cases[k]['role']);x,y=cases[a],cases[b];assert x['ids']==y['ids'] and x['prompt']==y['prompt'] and x['target']!=y['target']
 z={'pair':pk,'split':x['split'],'same_BPE_source':True,'opposite_targets':True}
 for mode,p in panels.items():
  q,s=p[a],p[b];rr,ss=q['row'],s['row'];z[mode]={'available_both':rr['full_rank'][0]['eventful']and ss['full_rank'][0]['eventful'],'exact_both':rr['exact_eos']and ss['exact_eos'],'first_winners_differ':rr['full_rank'][0]['eventful']and ss['full_rank'][0]['eventful']and rr['full_rank'][0].get('winner')!=ss['full_rank'][0].get('winner'),'actual_ach_at_prep':[q['preps'][0]['actual_ach_at_prep'],s['preps'][0]['actual_ach_at_prep']],'prep_chosen_diff':q['preps'][0]['chosen_sha']!=s['preps'][0]['chosen_sha'],'source_residual_raw_same':bool(q['mods'] and s['mods'] and q['mods'][0]['raw_sha']==s['mods'][0]['raw_sha']),'source_residual_changed':bool(q['mods']and s['mods']and q['mods'][0]['new_sha']!=s['mods'][0]['new_sha'])}
 rows.append(z)
summary={}
for label,rs in [('all',rows),('stock_already_eventful_both',[z for z in rows if z['stock']['available_both']]),('stock_not_eventful_both',[z for z in rows if not z['stock']['available_both']])]:
 summary[label]={m:{'n_pairs':len(rs),**{k:sum(z[m][k]for z in rs)for k in ('available_both','exact_both','first_winners_differ','prep_chosen_diff','source_residual_raw_same','source_residual_changed')}}for m in panels}
print(json.dumps({'scope':'paired same BPE input and opposite learned context-dependent target; explicit ACh-conditioned source cue, not spontaneous semantic chemistry proof','summary':summary,'rows':rows},indent=2))
