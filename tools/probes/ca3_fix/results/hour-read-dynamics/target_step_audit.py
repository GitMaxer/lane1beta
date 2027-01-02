"""Audit qualified same-pretarget actual source trials, retaining partial/abstained runs."""
import json,sys,collections,statistics
from pathlib import Path
p=Path(sys.argv[1]);r=[]
for line in p.read_text().splitlines():
 try:r.append(json.loads(line))
 except json.JSONDecodeError:break
arms=['stock','readout-off','hippo-off','ca3-off','tdr-off']
out={'terminal_complete':bool(r and r[-1].get('stage')=='summary'and r[-1].get('status')=='complete'),'total_actual_target_step_rows':sum(v['stage']=='target_step'for v in r),'abstentions':[v for v in r if v['stage']=='target_step_abstain'],'labels':{},'train_ticks':sum(v['ticks']for v in r if v['stage']=='train'),'train_updates':sum(y['updated']for v in r if v['stage']=='train'for y in v['credits']),'free_rows':sum(v['stage']=='free'for v in r),'free_ticks':sum(v['row']['physical_ticks']for v in r if v['stage']=='free')}
restored={(v['label'],v['arm'])for v in r if v['stage']=='restore'and v['exact']}
vf=[v for v in r if v['stage']=='free'and (v['label'],v['arm'])in restored]
out['group_restored_free_rows']=len(vf);out['group_restored_free_ticks']=sum(v['row']['physical_ticks']for v in vf)
out['restored_target_labels']=[v['label']for v in r if v['stage']=='target_step_restore'and v['exact']]
for lab in ['A360','B360']:
 q=[v for v in r if v['stage']=='target_step'and v['label']==lab];g={}
 for case in sorted({v['case']for v in q}):
  v={x['arm_name']:x for x in q if x['case']==case};assert len(v)==len(set(v))
  if 'stock'not in v:continue
  assert v['stock']['actual_score_sha']==v['stock']['native_stock_score_sha']
  assert all(x['pretarget_owner']==v['stock']['pretarget_owner']for x in v.values())
  g[case]=v
 complete={k:v for k,v in g.items()if set(v)==set(arms)}
 z={'actual_rows':len(q),'complete_cases':len(complete),'partial_cases':sorted(set(g)-set(complete)),'target_step_physical_ticks':sum(x['physical_ticks']for x in q),'families':{},'cases':g}
 for fam in ('A','B'):
  a=[v for k,v in complete.items()if k.startswith(fam)]
  z['families'][fam]={}
  for arm in arms:
   rows=[v[arm]for v in a];rank1=[v for v in rows if v['eventful']and v['metric']['rank']==1]
   paired=[(v['stock'],v[arm])for v in a if v['stock']['eventful']and v[arm]['eventful']]
   z['families'][fam][arm]={'n':len(rows),'eventful':sum(v['eventful']for v in rows),'rank1':len(rank1),'read_sha_equal_stock':sum(v[arm]['actual_read_sha']==v['stock']['actual_read_sha']for v in a),'score_sha_equal_stock':sum(v[arm]['actual_score_sha']==v['stock']['actual_score_sha']for v in a),'paired_eventful':len(paired),'mean_margin_delta':statistics.mean(y['metric']['margin']-x['metric']['margin']for x,y in paired)if paired else None}
 out['labels'][lab]=z
print(json.dumps(out,indent=2,allow_nan=False))
