"""Actual observed native CA3 margin calibration from trained cases only; no native modification."""
import gzip,json,statistics,collections
from pathlib import Path
P=Path(__file__).parent.parent/'architecture-role-cross-pair'
out={}
for seed in (2063,2069):
 for mode in ('mixed','ordered'):
  key=f'{seed}-{mode}'
  with gzip.open(P/f'{key}-results'/f'{key}-main.jsonl.gz','rt')as f:
   rows=[z['row']for line in f if (z:=json.loads(line))['stage']=='free' and z['label']=='after_A720']
  assert len(rows)==48
  data=[]
  for r in rows:
   if r['contrast']!='active':continue # semantic passive repeats same actual mapped path
   group=r['pair'].split('-')[1].split('_')[1]
   cat='cross'if group in ('p2','p3')else 'train'if r['split']=='train'else 'new_object'
   c=r['cleanup'][0]['actual']['candidates']
   assert len(c)>=2 and r['full_rank'][0]['eventful']
   data.append({'case':r['case_id'],'scope':cat,'top':c[0]['score'],'gap':c[0]['score']-c[1]['score'],'selected':r['prep'][0]['selected_ids'],'exact':r['exact_eos']})
  train=[z for z in data if z['scope']=='train'];assert len(train)==8
  # Fully specified train-only thresholds: min positive observed training gap
  # and min top score, fixed before examining heldout statistics.
  gap=min(z['gap']for z in train);top=min(z['top']for z in train)
  scopes={}
  for cat in ('train','cross','new_object'):
   rr=[z for z in data if z['scope']==cat];assert len(rr)==8
   scopes[cat]={'n':len(rr),'below_gap':sum(z['gap']<gap for z in rr),'below_top':sum(z['top']<top for z in rr),'exact':sum(z['exact']for z in rr),'actual':[z for z in rr],
     'gap_min_med_max':[min(z['gap']for z in rr),statistics.median(z['gap']for z in rr),max(z['gap']for z in rr)],'top_min_med_max':[min(z['top']for z in rr),statistics.median(z['top']for z in rr),max(z['top']for z in rr)]}
  out[key]={'thresholds_train_only':{'gap':gap,'top':top},'scopes':scopes}
print(json.dumps(out,indent=2))
