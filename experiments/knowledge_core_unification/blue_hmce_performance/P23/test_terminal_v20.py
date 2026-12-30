#!/usr/bin/env python3
"""Detached terminal type/consistency tests against frozen amended runner. No owner."""
import copy,sys,types,json
import torch
import audit_v20 as a
# Pin exact final candidate (it resolves source_chart from reviewed snapshot).
a.use_reviewed()
s=__import__('importlib.util').util.spec_from_file_location('final_v20',a.HERE/'final_runner.py');m=__import__('importlib.util').util.module_from_spec(s);s.loader.exec_module(m);c=a.c
known=('Alice','Daniel','James','Sophie')
charts={mode:c.Chart(known,mode) for mode in c.MODES};g=torch.Generator().manual_seed(721)
for i in range(9):
 for name in known:
  for role in c.ROLES:
   q=torch.randn(64,generator=g)
   for chart in charts.values():chart.observe(q,('observed_badge_role',role,name),training=True)
row=dict(stage='terminal',status='COMPLETE',same_owner=True,arms={})
for mode in m.ARMS:
 pairs=2 if mode=='factorized_adaptive'else 1
 one=dict(n=8,pairs=4,pre_exact=0,post_exact=pairs*2,post_first_eventful=8,post_learned_eos=8,eventful_incorrect_to_exact=pairs*2,both_exact=pairs,both_acquired=pairs,first_score_distinct=4)
 row['arms'][mode]=dict(total_W_path=1.,summary={k:dict(one)for k in ('train','pair_only','grammar_only','both')})
z=m.evaluate_terminal(row,charts);assert z['adaptive_strict_gain'] and not z['release_permitted'] and not z['independent_replication']
res={'valid_typed_summary_descriptive_only':True,'refused':{}}
for name,modify in [
 ('same_owner_string',lambda r:r.update(same_owner='false')),
 ('not_complete',lambda r:r.update(status='FAIL')),
 ('malformed_count',lambda r:r['arms']['factorized_adaptive']['summary']['both'].update(post_exact=True)),
 ('nonfinite_W',lambda r:r['arms']['factorized_adaptive'].update(total_W_path=float('nan'))),
 ('inconsistent_pair',lambda r:r['arms']['factorized_adaptive']['summary']['both'].update(both_acquired=4)),
 ('missing_stratum',lambda r:r['arms']['factorized_adaptive']['summary'].pop('train'))]:
 r=copy.deepcopy(row);modify(r)
 try:m.evaluate_terminal(r,charts);raise AssertionError(name)
 except RuntimeError as err:res['refused'][name]=str(err)
try:m.evaluate_terminal(row,{mode:c.Chart(known,mode)for mode in c.MODES});raise AssertionError('untrained')
except RuntimeError as err:res['refused']['untrained_charts']=str(err)
# Valid false owner must not qualify, not necessarily refused.
r=copy.deepcopy(row);r['same_owner']=False;res['false_owner_no_gain']=not m.evaluate_terminal(r,charts)['adaptive_strict_gain'];assert res['false_owner_no_gain']
print(json.dumps(res,indent=2,sort_keys=True))
