"""Detached measured first-write geometry; no active alternate policy."""
import json,sys,itertools
import numpy as np
from pathlib import Path
r=[json.loads(l)for l in Path(sys.argv[1]).read_text().splitlines()]
hist=[json.loads(l)for l in Path(sys.argv[2]).read_text().splitlines()]
pr={x['pair_index']:x for x in r if x['stage']=='train_prepare' and x['wave']==1}
cl={x['pair_index']:x for x in r if x['stage']=='train_cleanup' and x['wave']==1 and x['path']=='primary'}
im={x['pair_index']:x for x in r if x['stage']=='imprint' and x['wave']==1}
reg={x['pair_index']:x for x in r if x['stage']=='trace_register' and x['wave']==1}
initial={x['row']['case_id']:x['row'] for x in hist if x['stage']=='free' and x['label']=='initial'}
start=next(x for x in hist if x['stage']=='start')
casekey={x['prompt']:x['key'] for x in start['cases']}
def cos(a,b):
 x=np.array(a['values'],dtype=np.float64);y=np.array(b['values'],dtype=np.float64)
 return float(x@y/(np.linalg.norm(x)*np.linalg.norm(y)))
def bits(ids):
 return set(z for t in ids for z in [(t*2654435761)%2048,(t*1597334677+31)%2048,(t*381271489+97)%2048])
out=[]
# First train repetition only, all 6 distinct prompt pairs fixed in advance.
assert len(set(pr[i]['prompt'] for i in range(4)))==4
for i,j in itertools.combinations(range(4),2):
 p,q=pr[i],pr[j];x,y=im[i],im[j];a,b=set(cl[i]['sdr']['active']),set(cl[j]['sdr']['active'])
 row={'i':i,'j':j,'prompt_i':p['prompt'],'prompt_j':q['prompt'],'different_response':reg[i]['incoming']!=reg[j]['incoming'],'raw_cos':cos(p['raw'],q['raw']),'primary_cos':cos(cl[i]['query'],cl[j]['query']),'prepared_cos':cos(p['chosen'],q['chosen']),'primary_sdr_jaccard':len(a&b)/len(a|b),'source_sdr_i_only':sorted(a-b),'source_sdr_j_only':sorted(b-a),'native_write_poles':[x['returned_pole'],y['returned_pole']],'saved_response_bits_i_present_after_j':bits(x['response_content_ids']).issubset(set(y['stored_sdr']['active'])),'saved_response_bits_j_present_after_j':bits(y['response_content_ids']).issubset(set(y['stored_sdr']['active'])),'trace_status_after_i':reg[i]['returned'],'trace_status_after_j':reg[j]['returned']}
 f,g=[next(z for z in initial[casekey[t['prompt']]]['cleanup']if z['path']=='fallback') for t in (p,q)]
 assert f['detached']['stock_exact'] and g['detached']['stock_exact']
 row['historical_detached_all_ids_cos']=cos(f['detached']['query'],g['detached']['query'])
 out.append(row)
print(json.dumps(out,indent=2,allow_nan=False))
