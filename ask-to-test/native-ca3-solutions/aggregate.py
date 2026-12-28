"""Aggregate completed arm summaries; excluded partial runs are listed."""
import json,sys
from pathlib import Path
complete=[];partial=[];total={'free':0,'physical_eval_ticks':0,'training_ticks':0,'updated':0}
for p in sys.argv[1:]:
 s=json.loads(Path(p).read_text())
 if s['status']!='complete':partial.append(str(p));continue
 a=s['groups']['after_A360']; ss=s['summary'];w=s['waves']; b=s['groups'].get('after_B120')
 d={'seed':s['seed'],'panel':s['panel'],'arm':s['arm'],'A_exact':ss['A_final_exact'],'A_heldout':ss['A_heldout_exact'],'A_gate':ss['A_gate'],'B_after_training_exact':ss['B_after_training_exact'],'A_retained':ss['A_retained'],'poles_A':w['3']['bank']['n'],'ambiguous_reg_A':sum(x['ambiguous_register']for i,x in w.items()if x['family']=='A'),'cross_target_alias_A':a['aliases'].get('cross_target',0),'complete_alias_A':a['aliases'].get('complete_read_score',0),'available_A':a['counts']['available'],'A_physical_ticks':a['counts']['ticks'],'B_available':b['counts']['available']if b else None,'group_restore':all(x['restore']for x in s['groups'].values())}
 assert d['group_restore']
 for x in s['groups'].values():total['free']+=x['counts']['n'];total['physical_eval_ticks']+=x['counts']['ticks']
 total['training_ticks']+=sum(x['ticks']for x in w.values());total['updated']+=sum(x['actual_updated']for x in w.values())
 complete.append(d)
print(json.dumps({'completed':complete,'partial':partial,'total':total},indent=2))
