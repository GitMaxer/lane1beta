import json,sys,collections,statistics
from pathlib import Path
w=Path(sys.argv[1]);tag='2237-color';n=list(map(json.loads,(w/f'{tag}-main.jsonl').open()));assert n[-1]['status']=='complete'
assert n[0]['runtime']=='c91c016ec8b575663ba53bac8a9e4cf8255dbcddfa8ef65fb87a01170051691a'
h=next(z for z in n if z['stage']=='historical_comparison');assert h['exact']==h['n']==32
gates=[z['exact']for z in n if z['stage']=='train_gate'];assert len(gates)==8 and all(g['credit'] and all(g['after_fields'][k] for k in ('clock','W','bank','ach'))for g in gates)
scope=next(z['groups']['3']for z in n if z['stage']=='retry_scope'and z['ctx']==1);assert len(scope)==6
rows=[z for z in n if z['stage']=='retry'];assert len(rows)==24;inter=[z for z in n if z['stage']=='retry_intervention'];restore=[z for z in n if z['stage']=='retry_restore'];assert len(inter)==len(restore)==4 and all(z['exact'] for z in restore) and all(z['same_context_cue']for z in rows)
assert all(z['ctx']==1 and z['best']==3 for z in rows+inter+restore)
drops=[z['actual_drop']for z in inter if z['mode']!='global25'];assert max(drops)-min(drops)<1e-6
out={}
for mode in ('local_best','local_opposite','uniform_budget','global25'):
 rr=[z for z in rows if z['mode']==mode];assert {z['case']for z in rr}==set(scope)
 peaks=[]
 for z in rr:
  m=collections.defaultdict(int)
  for t in z['neural']:m[t['clock']]+=t['spikes']
  peaks.append(max(m.values(),default=0))
 out[mode]={'available':sum(z['row']['full_rank'][0]['eventful']for z in rr),'exact':sum(z['row']['exact_eos']for z in rr),'drop':next(z['actual_drop']for z in inter if z['mode']==mode),'peak_pyr_med':statistics.median(peaks),'peak_pyr_max':max(peaks),'first_zone':[next((t['zone']for t in z['neural']if t['spikes']),None)for z in rr]}
base=[z for z in n if z['stage']=='free'];assert len(base)==32
tr=[z for z in n if z['stage']=='train'];assert len(tr)==8
print(json.dumps({tag:{'free':len(base+rows),'eval_ticks':sum(z['row']['physical_ticks']for z in base+rows),'train_ticks':sum(z['ticks']for z in tr),'updates':sum(z['updates']for z in tr),'scope':scope,'modes':out,'historical':h,'train_gates':gates,'guard':(w/f'{tag}-guard.log').read_text()}},indent=2))
