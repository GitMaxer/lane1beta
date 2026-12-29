import gzip,json
from pathlib import Path
w=Path(__file__).parent;out={}
for name,seed in [('architecture-ach-type-wording-transport','2239'),(w.name,'2237')]:
 n=list(map(json.loads,gzip.open(w.parent/name/f'{seed}-color-main.jsonl.gz','rt')))
 base={z['case']:z for z in n if z['stage']=='free'and z['label']=='after_training'};cross={z['case']:z for z in n if z['stage']=='free'and z['label']=='cross_full'}
 assert len(base)==len(cross)==32
 rows=[]
 for k,z in cross.items():
  p=z['preps'][0]
  if p['transport']['view']!=1:continue
  old=k.replace('heldout-wording','train').replace('heldout-both','heldout-form');assert old!=k
  c=base[old];cp=c['preps'][0];b=base[k]
  rows.append({'case':k,'canonical_case':old,'routed_ids_equal':p['native_routed_text_ids']==cp['native_routed_text_ids'],'raw_query_equal':p['raw_sha']==cp['raw_sha'],'chosen_equal':p['chosen_sha']==cp['chosen_sha'],'poles_equal':p['poles']==cp['poles'],'read_equal':z['actual_first_read']['read']==c['actual_first_read']['read'],'actual_decisions_equal':z['row']['decision_ids']==c['row']['decision_ids'],'exact_equal':z['row']['exact_eos']==c['row']['exact_eos'],'available_equal':z['row']['full_rank'][0]['eventful']==c['row']['full_rank'][0]['eventful'],'original_exact':b['row']['exact_eos'],'new_exact':z['row']['exact_eos']})
 assert len(rows)==16 and all(z['routed_ids_equal']and z['chosen_equal']and z['poles_equal']and z['read_equal']and z['actual_decisions_equal']and z['exact_equal']and z['available_equal'] for z in rows)
 out[seed]={'changed':16,'native_canonical_geometry_equal':16,'raw_query_equal':sum(z['raw_query_equal']for z in rows),'stock_alternate_exact':sum(z['original_exact']for z in rows),'new_alternate_exact':sum(z['new_exact']for z in rows),'rows':rows}
print(json.dumps(out,indent=2))
